"""FFmpeg work: probing, cutting, 9:16 cropping, effects and burned-in captions."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

import captions
import effects
import framing

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

INSTALL_HELP = (
    "Install FFmpeg by running `winget install Gyan.FFmpeg` in PowerShell, then close "
    "and reopen the terminal and start the app again."
)


class RenderError(RuntimeError):
    """A problem with FFmpeg or a media file, worded for the user."""


class FFmpegMissingError(RenderError):
    pass


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    has_audio: bool


def require_ffmpeg() -> tuple[str, str]:
    """Return the ffmpeg and ffprobe paths, or raise a clear error."""
    paths = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe")}
    missing = [name for name, path in paths.items() if not path]
    if missing:
        raise FFmpegMissingError(f"{' and '.join(missing)} not found on PATH. {INSTALL_HELP}")
    return paths["ffmpeg"], paths["ffprobe"]


def probe(path: Path) -> MediaInfo:
    """Read duration, size and audio presence. Raises RenderError if unreadable."""
    _, ffprobe = require_ffmpeg()
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60, creationflags=NO_WINDOW,
        )
    except subprocess.TimeoutExpired as exc:
        raise RenderError("Reading the video file took too long. It may be damaged.") from exc
    if result.returncode != 0:
        raise RenderError("This file is not a readable video. It may be damaged or incomplete.")

    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise RenderError("This file has no video track.")
    try:
        duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    except ValueError:
        duration = 0.0
    if duration <= 0:
        raise RenderError("Could not read the video's duration. The file may be incomplete.")
    return MediaInfo(
        duration=duration,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


# --- Rendering --------------------------------------------------------------

def safe_filename(title: str, fallback: str = "clip") -> str:
    text = unicodedata.normalize("NFKC", title)
    text = re.sub(r"[^\w\- ]+", "", text)
    text = re.sub(r"\s+", "_", text).strip("_-")[:60]
    return text or fallback


def _read_audio(ffmpeg: str, source: Path, start: float, duration: float) -> np.ndarray:
    """The clip's audio as mono samples, or nothing if it cannot be read."""
    try:
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
             "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(effects.ANALYSIS_RATE),
             "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=120, creationflags=NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return np.zeros(0, np.float32)
    data = result.stdout[: len(result.stdout) // 2 * 2]
    return np.frombuffer(data, np.int16).astype(np.float32) / 32768


def _filter_graph(ranges: list[tuple[int, int]], video_effects: list[str], sounds: bool,
                  layout: str, shots: list[framing.Shot]) -> str:
    """Make the picture vertical, cut and join the kept ranges, then apply the effects."""
    fps = effects.FPS
    parts = [
        f"[0:v:0]fps={fps}[raw]",
        *framing.filters(layout, shots, "[raw]", "[v]"),
        "[0:a:0]aresample=48000,aformat=channel_layouts=stereo[a]",
    ]
    count = len(ranges)
    if count > 1:
        parts.append(f"[v]split={count}" + "".join(f"[vi{i}]" for i in range(count)))
        parts.append(f"[a]asplit={count}" + "".join(f"[ai{i}]" for i in range(count)))
        for i, (first, last) in enumerate(ranges):
            parts.append(f"[vi{i}]trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS[vo{i}]")
            # Tiny fades stop the joins from clicking.
            length = (last - first) / fps
            parts.append(
                f"[ai{i}]atrim=start={first / fps:.5f}:end={last / fps:.5f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d=0.01,afade=t=out:st={max(0, length - 0.01):.5f}:d=0.01[ao{i}]"
            )
        joined = "".join(f"[vo{i}][ao{i}]" for i in range(count))
        parts.append(f"{joined}concat=n={count}:v=1:a=1[v1][a1]")
    else:
        parts += ["[v]null[v1]", "[a]anull[a1]"]
    parts.append(f"[v1]{','.join([*video_effects, 'format=yuv420p'])}[vout]")
    if sounds:
        parts.append("[1:a]aformat=channel_layouts=stereo[s]")
        parts.append("[a1][s]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=0[aout]")
    else:
        parts.append("[a1]anull[aout]")
    return ";".join(parts)


def render_clip(
    source: Path,
    output: Path,
    start: float,
    end: float,
    words: list[dict],
    style: captions.CaptionStyle | None = captions.CaptionStyle(),
    edits: effects.Edits = effects.Edits(),
    hook: str = "",
    keywords: list[str] | None = None,
    font: str = captions.DEFAULT_FONT,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Cut start..end from source into an edited 1080x1920 MP4.

    style None leaves captions out. font is then still used for the hook title.
    """
    ffmpeg, _ = require_ffmpeg()
    if end - start <= 0:
        raise RenderError("The clip has no length.")
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.exists():
        raise RenderError("The source video is no longer available. Create the clips again.")
    partial = output.with_suffix(".part.mp4")

    # Word times relative to the clip.
    inside = [
        {**w, "start": max(0.0, w["start"] - start), "end": min(end, w["end"]) - start}
        for w in words if start <= (w["start"] + w["end"]) / 2 < end
    ]
    timed_out = threading.Event()
    process = timer = folder = None
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        # FFmpeg runs in this folder, so filters can use plain names instead of
        # Windows paths, which would need escaping.
        folder = Path(tempfile.mkdtemp(prefix="clip_"))

        ranges = [(0, max(1, int((end - start) * effects.FPS)))]
        if edits.cut_silences:
            audio = _read_audio(ffmpeg, source, start, end - start)
            ranges = effects.keep_ranges(audio, inside, end - start)
            inside = effects.move_words(inside, ranges)
        duration = sum(last - first for first, last in ranges) / effects.FPS
        inside = effects.mark_power_words(inside, keywords or [])
        punches = effects.plan_punches(inside, duration)

        shots = []
        if edits.framing == framing.SMART:
            info = probe(source)
            shots = framing.analyse(ffmpeg, source, start, end - start, info.width, info.height)

        video_effects = [effects.zoom_filter(punches)] if edits.zooms else []
        title = hook if edits.hook_title else ""
        if style or title:
            subtitles = captions.build_ass(inside, duration, style, title, font)
            (folder / "captions.ass").write_text(subtitles, encoding="utf-8")
            name = captions.FONTS[style.font if style else font].file
            shutil.copyfile(captions.FONT_FOLDER / name, folder / name)
            video_effects.append("ass=captions.ass:fontsdir=.")

        inputs = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(source)]
        if edits.sounds:
            effects.write_sounds(folder / "sounds.wav", punches, duration)
            inputs += ["-i", "sounds.wav"]
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *inputs,
            "-filter_complex", _filter_graph(ranges, video_effects, edits.sounds,
                                             edits.framing, shots),
            "-map", "[vout]", "-map", "[aout]", "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", "-progress", "pipe:1", str(partial),
        ]
        timeout = max(300, duration * 30)  # generous for slow CPUs, but never endless
        with tempfile.TemporaryFile() as errors_file:
            process = subprocess.Popen(
                command, cwd=folder, stdout=subprocess.PIPE, stderr=errors_file,
                text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
            )

            def stop() -> None:
                timed_out.set()
                process.kill()

            timer = threading.Timer(timeout, stop)
            timer.start()
            for line in process.stdout:
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.isdigit() and on_progress:
                    on_progress(min(1.0, int(value) / 1_000_000 / duration))
            process.wait()
            errors_file.seek(0)
            errors = errors_file.read().decode("utf-8", "replace").strip()

        if timed_out.is_set():
            raise RenderError(
                f"Rendering took longer than {timeout / 60:.0f} minutes and was stopped. "
                "Try shorter clips or a lower resolution source."
            )
        if process.returncode != 0:
            if "No such filter: 'ass'" in errors:
                raise RenderError(
                    f"Your FFmpeg build cannot burn captions (no libass). {INSTALL_HELP}"
                )
            if "No space left" in errors:
                raise RenderError("The disk is full. Free some space and try again.")
            raise RenderError("FFmpeg could not render the clip:\n" + errors[-600:])
        partial.replace(output)
        return output
    except OSError as exc:
        raise RenderError(f"Could not render the clip: {exc}") from exc
    finally:
        if timer:
            timer.cancel()
        if process:
            if process.poll() is None:  # e.g. the user pressed Stop in Streamlit
                process.kill()
                process.wait()
            process.stdout.close()
        partial.unlink(missing_ok=True)
        if folder:
            shutil.rmtree(folder, ignore_errors=True)

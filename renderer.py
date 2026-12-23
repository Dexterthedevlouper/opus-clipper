"""FFmpeg work: probing, cutting, 9:16 cropping and burned-in captions."""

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

WIDTH, HEIGHT = 1080, 1920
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


# --- Captions ---------------------------------------------------------------

ASS_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial,92,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,2,2,80,80,480,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
HIGHLIGHT = r"{\c&H00E5FF&}"  # yellow; ASS colours are BGR
RESET = r"{\c&HFFFFFF&}"


def _ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _ass_text(text: str) -> str:
    # Braces and backslashes are ASS control characters.
    text = text.replace("\\", "/").replace("{", "(").replace("}", ")")
    return " ".join(text.split()).upper()


def _group_words(words: list[dict], max_words: int = 4, max_chars: int = 20) -> list[list[dict]]:
    """Split words into short caption groups, breaking at pauses and sentence ends."""
    groups: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        if current:
            chars = sum(len(w["text"]) + 1 for w in current) + len(word["text"])
            pause = word["start"] - current[-1]["end"] > 0.6
            sentence_end = current[-1]["text"][-1:] in ".?!۔؟。"
            if len(current) >= max_words or chars > max_chars or pause or sentence_end:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    return groups


def build_ass(words: list[dict], start: float, end: float) -> str:
    """Build captions for one clip, highlighting each word as it is spoken."""
    clip_words = []
    for word in words:
        middle = (word["start"] + word["end"]) / 2
        text = _ass_text(word["text"])
        if text and start <= middle < end:
            clip_words.append({
                "text": text,
                "start": max(0.0, word["start"] - start),
                "end": min(end, word["end"]) - start,
            })

    lines = []
    groups = _group_words(clip_words)
    for g, group in enumerate(groups):
        # Keep the group up briefly after its last word, but never over the next group.
        group_end = group[-1]["end"] + 0.25
        if g + 1 < len(groups):
            group_end = min(group_end, groups[g + 1][0]["start"])
        group_end = min(group_end, end - start)
        for i, word in enumerate(group):
            word_end = group[i + 1]["start"] if i + 1 < len(group) else group_end
            if round(word_end * 100) <= round(word["start"] * 100):
                continue
            text = " ".join(
                f"{HIGHLIGHT}{w['text']}{RESET}" if j == i else w["text"]
                for j, w in enumerate(group)
            )
            lines.append(
                f"Dialogue: 0,{_ass_time(word['start'])},{_ass_time(word_end)},Caption,,0,0,0,,{text}"
            )
    return ASS_HEADER + "\n".join(lines) + "\n"


# --- Rendering --------------------------------------------------------------

def safe_filename(title: str, fallback: str = "clip") -> str:
    text = unicodedata.normalize("NFKC", title)
    text = re.sub(r"[^\w\- ]+", "", text)
    text = re.sub(r"\s+", "_", text).strip("_-")[:60]
    return text or fallback


def render_clip(
    source: Path,
    output: Path,
    start: float,
    end: float,
    words: list[dict],
    captions: bool = True,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Cut start..end from source into a captioned 1080x1920 MP4."""
    ffmpeg, _ = require_ffmpeg()
    duration = end - start
    if duration <= 0:
        raise RenderError("The clip has no length.")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".part.mp4")
    ass_file = output.with_suffix(".ass")

    filters = [
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase",
        f"crop={WIDTH}:{HEIGHT}",
        "setsar=1",
    ]
    if captions:
        ass_file.write_text(build_ass(words, start, end), encoding="utf-8")
        # A fixed relative name (FFmpeg runs in this folder) avoids having to
        # escape Windows drive letters, spaces and quotes inside a filter.
        shutil.copyfile(ass_file, output.parent / "_captions.ass")
        filters.append("ass=_captions.ass")
    filters.append("format=yuv420p")

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.3f}", "-i", str(Path(source).resolve()), "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn",
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-fpsmax", "30",
        "-c:a", "aac", "-b:a", "160k", "-ac", "2",
        "-movflags", "+faststart", "-progress", "pipe:1", str(partial),
    ]

    timeout = max(300, duration * 30)  # generous for slow CPUs, but never endless
    timed_out = threading.Event()
    process = None
    timer = None
    try:
        with tempfile.TemporaryFile() as errors_file:
            process = subprocess.Popen(
                command, cwd=output.parent, stdout=subprocess.PIPE, stderr=errors_file,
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
        (output.parent / "_captions.ass").unlink(missing_ok=True)

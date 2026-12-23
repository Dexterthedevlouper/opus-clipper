"""Local speech to text with faster-whisper, tuned to stay usable on slow CPUs."""

from __future__ import annotations

import gc
import importlib.util
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from renderer import NO_WINDOW, require_ffmpeg

AUTO = "auto"
MODELS = [AUTO, "tiny", "base", "small", "medium"]
LONG_VIDEO_SECONDS = 10 * 60  # above this, "auto" uses base instead of small on CPU


class TranscriptionError(RuntimeError):
    """A transcription problem, worded for the user."""


@dataclass
class Transcript:
    language: str
    model: str
    segments: list[dict]  # {"start", "end", "text"}
    words: list[dict]     # {"start", "end", "text"}
    covered_until: float  # seconds of the video that were transcribed
    complete: bool = True
    notes: list[str] = field(default_factory=list)


_loaded: dict = {"key": None, "model": None}


def _has_gpu() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _load(name: str, device: str):
    """Load a model, keeping only the latest one in memory."""
    if _loaded["key"] == (name, device):
        return _loaded["model"]
    from faster_whisper import WhisperModel

    _loaded.update(key=None, model=None)
    gc.collect()
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(name, device=device, compute_type=compute_type)
    _loaded.update(key=(name, device), model=model)
    return model


def _attempts(name: str, duration: float) -> list[tuple[str, str]]:
    """Model/device pairs to try in order, ending with a CPU-safe choice."""
    gpu = _has_gpu()
    if name == AUTO:
        name = "small" if gpu or duration <= LONG_VIDEO_SECONDS else "base"
    attempts = [(name, "cuda")] if gpu else []
    attempts.append((name, "cpu"))
    if name not in ("tiny", "base"):
        attempts.append(("base", "cpu"))
    return attempts


def _decode_audio(path: Path, duration: float) -> np.ndarray:
    """Read the audio as 16 kHz mono with FFmpeg.

    faster-whisper's own decoder breaks with PyAV 19, so it is not used.
    """
    ffmpeg, _ = require_ffmpeg()
    command = [ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
               "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    try:
        result = subprocess.run(command, capture_output=True, timeout=max(120, duration),
                                creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise TranscriptionError("Reading the audio took too long. The file may be damaged.") from exc
    samples = np.frombuffer(result.stdout[: len(result.stdout) // 2 * 2], np.int16)
    if result.returncode != 0 or not samples.size:
        detail = result.stderr.decode("utf-8", "replace").strip()[-300:]
        raise TranscriptionError(f"Could not read the audio track. {detail}")
    return samples.astype(np.float32) / 32768.0


def _word_list(segment) -> list[dict]:
    words: list[dict] = []
    for w in segment.words or []:
        text = w.word.strip()
        if not text:
            continue
        # Whisper splits "$10,000" into "$10" and ",000". Join such pieces back up.
        if words and not w.word[0].isspace() and text[0] in ",.%'’-":
            words[-1]["text"] += text
            words[-1]["end"] = round(float(w.end), 3)
        else:
            words.append(
                {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "text": text}
            )
    if words:
        return words
    # No word timing: spread the words evenly over the segment.
    texts = segment.text.split()
    step = (segment.end - segment.start) / max(1, len(texts))
    return [
        {"start": round(segment.start + i * step, 3),
         "end": round(segment.start + (i + 1) * step, 3), "text": t}
        for i, t in enumerate(texts)
    ]


def _run(model, name: str, audio: np.ndarray, duration: float, language: str | None,
         limit_seconds: float, on_progress) -> Transcript:
    deadline = time.monotonic() + limit_seconds
    # Silence detection needs onnxruntime, which has no Python 3.15 build yet.
    use_vad = importlib.util.find_spec("onnxruntime") is not None
    stream, info = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        word_timestamps=True,
        vad_filter=use_vad,
        condition_on_previous_text=False,  # avoids repetition loops on long audio
    )
    result = Transcript(info.language, name, [], [], covered_until=duration)
    # Segments are produced lazily, so the time limit can stop between them.
    for segment in stream:
        text = segment.text.strip()
        if text:
            result.segments.append(
                {"start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "text": text}
            )
            result.words.extend(_word_list(segment))
        if on_progress:
            on_progress(min(1.0, segment.end / duration))
        if time.monotonic() > deadline and segment.end < duration - 5:
            result.complete = False
            result.covered_until = float(segment.end)
            result.notes.append(
                f"Transcription reached the {limit_seconds / 60:.0f} minute time limit, so clips "
                f"come from the first {segment.end / 60:.1f} of {duration / 60:.1f} minutes. "
                "Pick a smaller Whisper model or raise the limit to cover the rest."
            )
            break
    return result


def transcribe(
    path: Path,
    duration: float,
    model_name: str = AUTO,
    language: str | None = None,
    limit_minutes: float = 30,
    on_progress: Callable[[float], None] | None = None,
) -> Transcript:
    """Transcribe a video. Finished transcripts are cached next to the video."""
    cache = path.with_name(f"{path.stem}.{model_name}.{language or 'auto'}.json")
    if cache.exists():
        try:
            return Transcript(**json.loads(cache.read_text(encoding="utf-8")))
        except (ValueError, TypeError, OSError):
            pass  # unreadable cache: transcribe again

    audio = _decode_audio(path, duration)
    last_error: Exception | None = None
    notes: list[str] = []
    for name, device in _attempts(model_name, duration):
        try:
            model = _load(name, device)
            transcript = _run(model, name, audio, duration, language,
                              limit_minutes * 60, on_progress)
            break
        except ImportError as exc:
            raise TranscriptionError(
                f"faster-whisper is not installed correctly ({exc}). "
                "Follow the install steps in README.md."
            ) from exc
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            last_error = exc
            _loaded.update(key=None, model=None)
            notes.append(f"Whisper '{name}' on {device} failed, so a safer setup was used.")
    else:
        detail = str(last_error)[:300]
        text = detail.lower()
        if any(s in text for s in ("huggingface", "connection", "resolve", "snapshot", "internet")):
            raise TranscriptionError(
                "Could not download the Whisper model. The first run needs internet access. "
                f"Details: {detail}"
            ) from last_error
        raise TranscriptionError(f"Transcription failed: {detail}") from last_error

    transcript.notes = notes + transcript.notes
    if not transcript.words:
        raise TranscriptionError("No speech was found in this video.")
    if transcript.complete and not notes:  # a fallback result should not stick
        try:
            cache.write_text(json.dumps(asdict(transcript), ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # the cache only saves time
    return transcript

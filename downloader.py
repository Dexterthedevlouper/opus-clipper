"""Get the source video: download from YouTube or validate an uploaded MP4."""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable
from urllib.parse import parse_qs, urlparse

from renderer import RenderError, probe, require_ffmpeg

VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
INVALID_URL = (
    "That is not a YouTube video link. Use a link like "
    "https://www.youtube.com/watch?v=VIDEO_ID or https://youtu.be/VIDEO_ID."
)


class DownloadError(RuntimeError):
    """A problem getting the source video, worded for the user."""


@dataclass
class SourceVideo:
    path: Path
    title: str
    duration: float


def parse_youtube_id(url: str) -> str:
    """Return the video ID from a YouTube URL, or raise DownloadError."""
    url = url.strip()
    if not url:
        raise DownloadError("Enter a YouTube link.")
    if "://" not in url:
        url = "https://" + url
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
    except ValueError as exc:
        raise DownloadError(INVALID_URL) from exc

    parts = [p for p in parsed.path.split("/") if p]
    video_id = ""
    if parsed.scheme in ("http", "https"):
        if host == "youtu.be" and parts:
            video_id = parts[0]
        elif host in YOUTUBE_HOSTS:
            if parts[:1] == ["watch"]:
                video_id = parse_qs(parsed.query).get("v", [""])[0]
            elif len(parts) >= 2 and parts[0] in ("shorts", "live", "embed"):
                video_id = parts[1]
    if not VIDEO_ID.match(video_id):
        raise DownloadError(INVALID_URL)
    return video_id


def _check(path: Path, title: str, max_minutes: float) -> SourceVideo:
    try:
        info = probe(path)
    except RenderError as exc:
        raise DownloadError(str(exc)) from exc
    if not info.has_audio:
        raise DownloadError("This video has no audio, so there is no speech to find clips in.")
    _check_length(info.duration, max_minutes)
    return SourceVideo(path=path, title=title, duration=info.duration)


def _check_length(duration: float, max_minutes: float) -> None:
    if duration > max_minutes * 60:
        raise DownloadError(
            f"This video is {duration / 60:.0f} minutes long and the limit is "
            f"{max_minutes:.0f}. Raise the limit in the sidebar or use a shorter video."
        )


def _js_runtimes() -> dict:
    """YouTube needs a JavaScript runtime. yt-dlp only looks for Deno by default."""
    runtimes: dict = {"deno": {}, "node": {}}
    bundled = Path(sys.executable).parent / "deno"  # from the deno pip package on Linux
    if bundled.exists():
        runtimes["deno"] = {"path": str(bundled)}
    return runtimes


def _friendly_error(message: str) -> str:
    text = message.lower()
    if "confirm you" in text and "bot" in text:
        return (
            "YouTube asked for a sign-in to prove you are not a bot. Wait a while and try again, "
            "or download the video another way and upload the MP4."
        )
    if "403" in text and "forbidden" in text:
        return (
            "YouTube blocked this download. It often does this to shared cloud servers. "
            "Choose Upload MP4 and use the video file instead. If you run the app on your own "
            'computer, updating yt-dlp may help: `python -m pip install -U "yt-dlp[default]"`'
        )
    if "private video" in text:
        return "This video is private."
    if "confirm your age" in text or "age-restricted" in text:
        return "This video is age-restricted and cannot be downloaded without signing in."
    if "members-only" in text or "join this channel" in text:
        return "This video is for channel members only."
    if "unavailable" in text or "removed" in text or "terminated" in text:
        return "This video is unavailable. It may be deleted or blocked in your country."
    if any(s in text for s in ("getaddrinfo", "timed out", "connection", "failed to resolve")):
        return "Could not reach YouTube. Check your internet connection and try again."
    detail = re.sub(r"\x1b\[[0-9;]*m", "", message).removeprefix("ERROR: ")[:300]
    return (
        f"YouTube download failed: {detail}\n\nYouTube changes often. Updating usually fixes this: "
        '`python -m pip install -U "yt-dlp[default]"`'
    )


def download_youtube(
    url: str,
    folder: Path,
    max_minutes: float,
    on_progress: Callable[[float], None] | None = None,
) -> SourceVideo:
    """Download a YouTube video as MP4 (up to 1080p). Reuses an earlier download."""
    video_id = parse_youtube_id(url)
    require_ffmpeg()

    import yt_dlp

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"yt_{video_id}.mp4"

    # Video and audio are separate downloads that each run 0-100%.
    seen: list[str] = []

    def hook(status: dict) -> None:
        if status.get("status") != "downloading" or not on_progress:
            return
        name = status.get("filename", "")
        if name not in seen:
            seen.append(name)
        total = status.get("total_bytes") or status.get("total_bytes_estimate")
        if total:
            part = min(1.0, status.get("downloaded_bytes", 0) / total)
            on_progress(part * 0.9 if len(seen) == 1 else 0.9 + part * 0.1)

    options = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "format_sort": ["vcodec:h264"],
        "merge_output_format": "mp4",
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        "outtmpl": str(folder / f"yt_{video_id}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "socket_timeout": 30,
        "retries": 5,
        "progress_hooks": [hook],
        "js_runtimes": _js_runtimes(),
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            if info.get("live_status") in ("is_live", "is_upcoming"):
                raise DownloadError("Live and upcoming streams are not supported. Use a finished video.")
            _check_length(float(info.get("duration") or 0), max_minutes)
            title = info.get("title") or video_id
            if not target.exists():
                ydl.process_ie_result(info, download=True)
    except yt_dlp.utils.YoutubeDLError as exc:
        raise DownloadError(_friendly_error(str(exc))) from exc
    except OSError as exc:
        raise DownloadError(f"Could not save the video: {exc}") from exc

    if not target.exists():
        raise DownloadError("The download finished but no MP4 was produced. Try another video.")
    return _check(target, title, max_minutes)


def save_upload(upload: BinaryIO, name: str, folder: Path, max_minutes: float) -> SourceVideo:
    """Store an uploaded MP4 under a content-based name and validate it."""
    if Path(name).suffix.lower() != ".mp4":
        raise DownloadError("Only MP4 files are supported.")
    folder.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()
    upload.seek(0)
    while chunk := upload.read(1024 * 1024):
        digest.update(chunk)
    target = folder / f"upload_{digest.hexdigest()[:16]}.mp4"
    if not target.exists():
        temporary = target.with_suffix(".part")
        upload.seek(0)
        try:
            with temporary.open("wb") as out:
                shutil.copyfileobj(upload, out, 1024 * 1024)
            temporary.replace(target)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise DownloadError(f"Could not save the upload: {exc}") from exc
    try:
        return _check(target, Path(name).stem, max_minutes)
    except DownloadError:
        target.unlink(missing_ok=True)  # do not keep files the app cannot use
        raise

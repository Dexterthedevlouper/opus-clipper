"""Streamlit UI for the local AI video clipper. Run with: streamlit run app.py"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import clipper_ai as ai
from downloader import DownloadError, download_youtube, parse_youtube_id, save_upload
from renderer import FFmpegMissingError, RenderError, render_clip, require_ffmpeg, safe_filename
from transcriber import MODELS, TranscriptionError, transcribe

ROOT = Path(__file__).resolve().parent
# Streamlit Community Cloud runs apps from /mount/src. There the app is shared, so files are
# temporary and every visitor must bring their own API key.
HOSTED = ROOT.as_posix().startswith("/mount/src") or os.getenv("CLIPPER_HOSTED") == "1"
DATA = Path(tempfile.gettempdir()) / "clipper" if HOSTED else ROOT
WORK, OUTPUT = DATA / "work", DATA / "output"
KEEP_SECONDS = 60 * 60  # how long the shared app keeps files
CUSTOM = "Other (type a model ID)"
KEYS = {
    ai.GEMINI: ("GEMINI_API_KEY", "https://aistudio.google.com/apikey"),
    ai.OPENROUTER: ("OPENROUTER_API_KEY", "https://openrouter.ai/keys"),
}

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="AI Video Clipper", page_icon="🎬", layout="wide")


@st.cache_resource
def job_lock() -> threading.Lock:
    """One lock for all visitors: the computer can only handle one video at a time."""
    return threading.Lock()


def delete_old_files() -> None:
    """Shared app only. Local files belong to the user and are never deleted."""
    cutoff = time.time() - KEEP_SECONDS
    for folder in (WORK, OUTPUT):
        for path in folder.glob("*") if folder.exists() else []:
            if path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)


@st.cache_data(ttl=3600, show_spinner=False)
def openrouter_models() -> list[str]:
    return ai.list_free_openrouter_models()


def clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def sidebar() -> dict:
    with st.sidebar:
        st.header("AI model")
        provider = st.radio("Provider", [ai.GEMINI, ai.OPENROUTER])
        env_name, key_url = KEYS[provider]
        env_key = "" if HOSTED else os.getenv(env_name, "").strip()
        typed = st.text_input(
            f"{provider} API key", type="password", key=f"key_{env_name}",
            placeholder="Using the key from .env" if env_key else "Paste your key",
            help="Only kept for this session and never saved." if HOSTED else
            "Only kept for this session. A key typed here is used instead of the one in .env.",
        )
        if not (typed or env_key):
            st.caption(f"[Get a free key]({key_url})")

        models = ai.GEMINI_MODELS if provider == ai.GEMINI else openrouter_models()
        model = st.selectbox("Model", [*models, CUSTOM], key=f"model_{env_name}")
        if model == CUSTOM:
            model = st.text_input("Model ID", key=f"custom_{env_name}")

        st.header("Transcription")
        whisper = st.selectbox(
            "Whisper model", ["base", "tiny", "small"] if HOSTED else MODELS,
            help="Smaller models are faster but less accurate." + ("" if HOSTED else
                 " Auto uses small for videos up to 10 minutes and base for longer ones."),
        )
        language = st.text_input(
            "Language code (optional)", placeholder="Detect automatically", max_chars=3,
            help="For example en, ur, hi or es. Setting it helps when detection gets it wrong.",
        )
        limit = st.slider(
            "Transcription time limit (minutes)", 5, 30 if HOSTED else 180, 15 if HOSTED else 30, 5,
            help="When time runs out, clips are made from the part already transcribed.",
        )
        max_minutes = st.slider("Longest video allowed (minutes)", 10, 60 if HOSTED else 240,
                                30 if HOSTED else 120, 10)
    return dict(provider=provider, api_key=typed or env_key, model=model, whisper=whisper,
                language=language.strip().lower() or None, limit=limit, max_minutes=max_minutes)


def run(settings: dict, url: str | None, upload, count: int, lengths: tuple[int, int],
        captions: bool) -> None:
    """Run the whole pipeline, storing clips in the session as they finish."""
    bar = st.progress(0.0, "Starting")

    def stage(low: float, high: float, label: str):
        bar.progress(low, label)
        return lambda part: bar.progress(
            low + (high - low) * max(0.0, min(1.0, part)), f"{label} ({part:.0%})"
        )

    if url is not None:
        video = download_youtube(url, WORK, settings["max_minutes"],
                                 stage(0.0, 0.15, "Downloading video"))
    else:
        stage(0.0, 0.15, "Checking video")
        video = save_upload(upload, upload.name, WORK, settings["max_minutes"])

    transcript = transcribe(
        video.path, video.duration, settings["whisper"], settings["language"], settings["limit"],
        stage(0.15, 0.6, "Transcribing (the first run also downloads the Whisper model)"),
    )
    result = {"title": video.title, "clips": [], "notes": list(transcript.notes)}
    st.session_state.result = result

    stage(0.6, 0.7, f"Choosing clips with {settings['model']}")
    clips = ai.find_clips(settings["provider"], settings["api_key"], settings["model"],
                          transcript.segments, transcript.words, count, *lengths)
    if len(clips) < count:
        result["notes"].append(f"Clips found: {len(clips)} of the {count} you asked for.")

    folder = OUTPUT / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe_filename(video.title, 'video')[:30]}_{uuid.uuid4().hex[:6]}"
    result["folder"] = str(folder)
    for i, clip in enumerate(clips):
        progress = stage(0.7 + 0.3 * i / len(clips), 0.7 + 0.3 * (i + 1) / len(clips),
                         f"Rendering clip {i + 1} of {len(clips)}")
        output = folder / f"{i + 1:02d}_{safe_filename(clip.title)}.mp4"
        try:
            render_clip(video.path, output, clip.start_time, clip.end_time,
                        transcript.words, captions, progress)
        except FFmpegMissingError:
            raise
        except RenderError as exc:  # one bad clip should not lose the others
            result["notes"].append(f"Clip {i + 1} ({clip.title}) failed: {exc}")
            continue
        result["clips"].append((clip, str(output)))
    bar.empty()


def show_result(result: dict) -> None:
    for note in result["notes"]:
        st.warning(note)
    if not result["clips"]:
        return
    st.subheader(f"Clips from {result['title']}")
    if HOSTED:
        st.caption("Download your clips now. They are deleted after about an hour.")
    else:
        st.caption(f"Saved in {result['folder']}")
    columns = st.columns(3)
    for i, (clip, path) in enumerate(result["clips"]):
        with columns[i % 3]:
            if not Path(path).exists():
                st.info(f"{clip.title}: the file was moved or deleted.")
                continue
            st.video(path)
            st.markdown("**Title**")
            st.text(clip.title)
            st.markdown("**Hook**")
            st.text(clip.hook)
            st.markdown("**Why it could work**")
            st.text(clip.reason)
            st.caption(f"{clock(clip.start_time)} to {clock(clip.end_time)} "
                       f"({clip.end_time - clip.start_time:.0f} seconds)")
            st.download_button("Download MP4", Path(path).read_bytes(), Path(path).name,
                               "video/mp4", key=f"download_{path}", on_click="ignore")


def main() -> None:
    settings = sidebar()
    st.title("AI Video Clipper")
    st.write("Turn a long video into vertical clips with captions.")

    try:
        require_ffmpeg()
    except FFmpegMissingError as exc:
        st.error(str(exc))
        st.stop()

    sources = ["Upload MP4", "YouTube link"] if HOSTED else ["YouTube link", "Upload MP4"]
    source = st.radio("Video source", sources, horizontal=True)
    url = upload = None
    if source == "YouTube link":
        url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
        if HOSTED:
            st.caption("YouTube usually blocks downloads from this shared server. "
                       "Uploading the MP4 is more reliable.")
    else:
        upload = st.file_uploader("MP4 file", type=["mp4"])

    left, right = st.columns(2)
    count = left.slider("Number of clips", 3, 5, 3)
    lengths = right.slider("Clip length (seconds)", 10, 120, (20, 60), 5)
    captions = st.checkbox("Burn in captions", value=True)

    if st.button("Create clips", type="primary"):
        st.session_state.pop("result", None)
        try:
            # Check everything cheap before the slow steps.
            if not settings["api_key"]:
                raise ai.LLMError(f"Enter your {settings['provider']} API key in the sidebar.")
            if not settings["model"].strip():
                raise ai.LLMError("Enter a model ID in the sidebar.")
            if url is not None:
                parse_youtube_id(url)
            elif upload is None:
                raise DownloadError("Choose an MP4 file first.")
            if lengths[1] - lengths[0] < 5:
                raise ai.LLMError("Leave at least 5 seconds between the shortest and longest clip length.")
            lock = job_lock()
            if not lock.acquire(blocking=False):
                with st.spinner("Another video is being processed. Yours starts when it is done."):
                    while not lock.acquire(timeout=1):
                        st.empty()  # lets Streamlit stop this run if the visitor leaves
            try:
                if HOSTED:
                    delete_old_files()
                run(settings, url, upload, count, lengths, captions)
            finally:
                lock.release()
        except (DownloadError, TranscriptionError, ai.LLMError, RenderError) as exc:
            st.error(str(exc))

    if "result" in st.session_state:
        show_result(st.session_state.result)


main()

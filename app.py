"""Streamlit UI for the local AI video clipper. Run with: streamlit run app.py"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import clipper_ai as ai
from captions import (DEFAULT_FONT, FONTS, POSITIONS, SIZES, CaptionStyle, font_sample,
                      style_preview)
from downloader import DownloadError, download_youtube, parse_youtube_id, save_upload
from effects import Edits
from framing import FILL, FRAMINGS, FULL, SMART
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


@dataclass(frozen=True)
class Look:
    """Everything about how clips are styled and edited."""
    style: CaptionStyle
    edits: Edits
    captions: bool
    ai_font: bool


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


@contextmanager
def one_at_a_time():
    """Wait for any other visitor's video, then hold the computer for this one."""
    lock = job_lock()
    if not lock.acquire(blocking=False):
        with st.spinner("Another video is being processed. Yours starts when it is done."):
            while not lock.acquire(timeout=1):
                st.empty()  # lets Streamlit stop this run if the visitor leaves
    try:
        if HOSTED:
            delete_old_files()
        yield
    finally:
        lock.release()


def stages(bar):
    """Make progress callbacks that each cover one part of the bar."""
    def stage(low: float, high: float, label: str):
        bar.progress(min(1.0, low), label)
        return lambda part: bar.progress(
            min(1.0, low + (high - low) * max(0.0, min(1.0, part))), f"{label} ({part:.0%})"
        )
    return stage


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
        look: Look) -> None:
    """Run the whole pipeline, storing clips in the session as they finish."""
    bar = st.progress(0.0, "Starting")
    stage = stages(bar)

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

    result.update(video=str(video.path), words=transcript.words, picks=clips)
    render_all(result, look, stage, 0.7)
    bar.empty()


def render_all(result: dict, look: Look, stage, begin: float) -> None:
    """Render every chosen clip in the given look, into a new folder."""
    name = safe_filename(result["title"], "video")[:30]
    folder = OUTPUT / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}_{uuid.uuid4().hex[:6]}"
    result.update(folder=str(folder), clips=[], failed=[], look=look)
    clips = result["picks"]
    share = (1 - begin) / len(clips)
    for i, clip in enumerate(clips):
        progress = stage(begin + share * i, begin + share * (i + 1),
                         f"Rendering clip {i + 1} of {len(clips)}")
        output = folder / f"{i + 1:02d}_{safe_filename(clip.title)}.mp4"
        font = clip.font if look.ai_font else look.style.font
        for last_try in (False, True):  # a busy computer can make one render fail
            try:
                render_clip(Path(result["video"]), output, clip.start_time, clip.end_time,
                            result["words"],
                            replace(look.style, font=font) if look.captions else None,
                            look.edits, clip.hook, clip.keywords, font, progress)
                result["clips"].append((clip, str(output)))
                break
            except FFmpegMissingError:
                raise
            except RenderError as exc:  # one bad clip should not lose the others
                if last_try:
                    result["failed"].append(f"Clip {i + 1} ({clip.title}) failed: {exc}")


def show_result(result: dict, look: Look) -> None:
    for note in result["notes"] + result.get("failed", []):
        st.warning(note)
    if not result.get("picks"):
        return
    st.subheader(f"Clips from {result['title']}")
    if HOSTED:
        st.caption("Download your clips now. They are deleted after about an hour.")
    else:
        st.caption(f"Saved in {result['folder']}")
    if st.button("Apply the style above to these clips", icon=":material/brush:",
                 disabled=look == result["look"],
                 help="Renders the same clips again with the font, colours and effects chosen "
                      "above. It does not use the AI or your key. Change a setting first."):
        bar = st.progress(0.0, "Starting")
        with one_at_a_time():
            render_all(result, look, stages(bar), 0.0)
        st.rerun()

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
            st.caption(f"{clock(clip.start_time)} to {clock(clip.end_time)} in the video. "
                       f"Font the AI suggests: {clip.font}")
            st.download_button("Download MP4", Path(path).read_bytes(), Path(path).name,
                               "video/mp4", key=f"download_{path}", on_click="ignore")


def choose_font(name: str) -> None:
    st.session_state.font = name


def style_picker() -> Look:
    """Font gallery, caption settings, effects and a live preview."""
    st.subheader("Caption style")
    st.session_state.setdefault("font", DEFAULT_FONT)
    show_captions = st.checkbox("Add captions", value=True)
    ai_font = st.checkbox(
        "Let the AI pick the font for each clip",
        help="The AI matches the font to the mood of the clip. Turn this off to pick one yourself.",
    )
    settings, preview = st.columns([3, 1], gap="large")
    with settings:
        if ai_font:
            st.caption("The AI will choose from these fonts.")
        gallery = st.container(horizontal=True)  # wraps to fit narrow windows
        for name, font in FONTS.items():
            with gallery.container(width=150):
                chosen = not ai_font and st.session_state.font == name
                st.image(font_sample(name), alt=f"Sample of the {name} font")
                st.button(name, key=f"font_{name}", on_click=choose_font, args=(name,),
                          type="primary" if chosen else "secondary", disabled=ai_font,
                          icon=":material/check:" if chosen else None, width="stretch")
                st.caption(font.best_for)

        row = st.container(horizontal=True, gap="large")
        size = row.segmented_control("Size", list(SIZES), default="Medium", required=True)
        position = row.segmented_control("Position", POSITIONS, default="Lower", required=True)
        plain = CaptionStyle()
        colors = st.columns(3)
        text_color = colors[0].color_picker("Text", plain.text_color)
        spoken_color = colors[1].color_picker("Word being spoken", plain.spoken_color)
        power_color = colors[2].color_picker("Power words", plain.power_color)
        first, second = st.columns(2)
        uppercase = first.checkbox("ALL CAPS", value=True)
        animate = second.checkbox("Pop-in animation", value=True)

        st.subheader("Framing")
        layout = st.segmented_control("What the vertical video shows", FRAMINGS, default=SMART,
                                      required=True)
        st.caption({
            SMART: "Follows faces. When people or text do not fit, it shows more of the picture "
                   "over a blurred background.",
            FULL: "Always shows the whole picture over a blurred background. Nothing is cut off.",
            FILL: "Fills the screen with the middle of the picture. The sides are cut off.",
        }[layout])

        st.subheader("Editing effects")
        first, second = st.columns(2)
        edits = Edits(
            zooms=first.checkbox("Zooms", value=True, help="A slow drift, plus quick zooms on power words."),
            sounds=second.checkbox("Sound effects", value=True,
                                   help="Whoosh, pop, ding and bass hit, timed to the zooms."),
            cut_silences=first.checkbox("Cut silences", value=True,
                                        help="Removes quiet gaps between words. Clips get a little shorter."),
            hook_title=second.checkbox("Hook title", value=True,
                                       help="Shows the AI's hook at the top for the first 3 seconds."),
            framing=layout,
        )
    style = CaptionStyle(st.session_state.font, size, text_color, spoken_color, power_color,
                         position, uppercase, animate)
    with preview:
        st.image(style_preview(style, show_captions, edits.hook_title),
                 caption="Preview", alt="Preview of the captions on a vertical video")
    return Look(style, edits, show_captions, ai_font)


def main() -> None:
    settings = sidebar()
    st.title("AI Video Clipper")
    st.write("Turn a long video into vertical clips with captions, zooms and sound effects.")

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
    look = style_picker()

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
            with one_at_a_time():
                run(settings, url, upload, count, lengths, look)
        except (DownloadError, TranscriptionError, ai.LLMError, RenderError) as exc:
            st.error(str(exc))

    if "result" in st.session_state:
        try:
            show_result(st.session_state.result, look)
        except RenderError as exc:
            st.error(str(exc))


main()

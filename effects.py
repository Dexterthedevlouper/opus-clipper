"""Automatic editing: silence cuts, zooms and sound effects for one clip."""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 30
ANALYSIS_RATE = 16000
SOUND_RATE = 48000


@dataclass(frozen=True)
class Edits:
    zooms: bool = True
    cut_silences: bool = True
    sounds: bool = True
    hook_title: bool = True
    framing: str = "Smart"  # one of framing.FRAMINGS


@dataclass
class Punch:
    """A moment that gets a zoom and a sound."""
    start: float
    end: float
    sound: str


# --- Silence cuts -----------------------------------------------------------

def keep_ranges(audio: np.ndarray, words: list[dict], duration: float) -> list[tuple[int, int]]:
    """Frame ranges to keep. Cuts long gaps between words, but only where it is truly quiet,
    so laughter, music and action between words survive."""
    total = max(1, int(duration * FPS))
    step = ANALYSIS_RATE // 50  # 20 ms
    blocks = audio[: len(audio) // step * step].reshape(-1, step)
    if len(words) < 2 or not len(blocks):
        return [(0, total)]
    level = np.sqrt((blocks ** 2).mean(axis=1))
    speech = np.concatenate([level[int(w["start"] * 50): int(w["end"] * 50) + 1] for w in words])
    if not speech.size:
        return [(0, total)]
    quiet = level < max(np.percentile(speech, 75) * 0.1, 1e-4)

    ranges, position = [], 0
    for before, after in zip(words, words[1:]):
        # Whisper's word times can be off by a little, so leave room on both sides.
        first, last = int((before["end"] + 0.18) * 50), int((after["start"] - 0.18) * 50)
        if last - first < 15 or not quiet[first:last].any():
            continue
        # Longest quiet stretch inside the gap.
        padded = np.concatenate([[0], quiet[first:last].astype(int), [0]])
        edges = np.flatnonzero(np.diff(padded))
        starts, ends = edges[::2], edges[1::2]
        longest = int(np.argmax(ends - starts))
        if ends[longest] - starts[longest] < 15:  # under 0.3 seconds is not worth a cut
            continue
        cut_from = round((first + starts[longest]) / 50 * FPS)
        cut_to = round((first + ends[longest]) / 50 * FPS)
        if cut_from > position and cut_to < total:
            ranges.append((position, cut_from))
            position = cut_to
    ranges.append((position, total))
    return ranges


def move_words(words: list[dict], ranges: list[tuple[int, int]]) -> list[dict]:
    """Shift word times to match the shortened clip."""
    def moved(time: float) -> float:
        done = 0
        for start, end in ranges:
            if time * FPS < end:
                return (done + max(0.0, time * FPS - start)) / FPS
            done += end - start
        return done / FPS

    return [{**w, "start": moved(w["start"]), "end": moved(w["end"])} for w in words]


# --- Power words, zooms and sound timing ------------------------------------

def _plain(text: str) -> str:
    return re.sub(r"[^\w]", "", text.casefold())


def mark_power_words(words: list[dict], keywords: list[str]) -> list[dict]:
    """Flag the AI's keywords, plus anything with a number, without flagging too many."""
    wanted = {_plain(part) for keyword in keywords for part in keyword.split()}
    wanted = {w for w in wanted if len(w) > 3 or any(c.isdigit() for c in w)}
    marked, last = [], -10.0
    for word in words:
        plain = _plain(word["text"])
        hit = plain in wanted or any(c.isdigit() for c in plain)
        power = bool(plain) and hit and word["start"] - last >= 1.0
        if power:
            last = word["start"]
        marked.append({**word, "power": power})
    return marked


def plan_punches(words: list[dict], duration: float) -> list[Punch]:
    """Choose zoom moments: power words first, then sentence starts to fill long stretches."""
    punches: list[Punch] = []

    def add(index: int, sound: str) -> None:
        start = words[index]["start"]
        end = min(start + 1.8, duration)
        for word in words[index:]:  # hold until the sentence ends, if that comes sooner
            if word["text"][-1:] in ".?!" and word["end"] >= start + 0.8:
                end = min(end, word["end"])
                break
        punches.append(Punch(start, end, sound))

    previous_ends = True
    for i, word in enumerate(words):
        since = word["start"] - (punches[-1].end if punches else -1.0)
        if word.get("power") and since >= 2:
            number = any(c.isdigit() for c in word["text"])
            add(i, "ding" if number else ("hit" if len(punches) % 2 else "pop"))
        elif previous_ends and i and since >= 6:
            add(i, "whoosh")
        previous_ends = word["text"][-1:] in ".?!"
    return punches


def zoom_filter(punches: list[Punch]) -> str:
    """A slow drift plus quick punch-ins. The perspective filter moves by parts of a
    pixel, so the slow movement does not shake."""
    time = f"(on/{FPS})"
    amount = f"0.01*(1-cos(0.6*{time}))"
    if punches:
        amount += "+0.055*(" + "+".join(
            f"between({time},{p.start:.2f},{p.end:.2f})*min(({time}-{p.start:.2f})/0.12,1)"
            for p in punches
        ) + ")"
    left, right = f"W*({amount})", f"W-W*({amount})"
    top, bottom = f"H*({amount})", f"H-H*({amount})"
    return (f"perspective=x0='{left}':y0='{top}':x1='{right}':y1='{top}':"
            f"x2='{left}':y2='{bottom}':x3='{right}':y3='{bottom}':eval=frame")


# --- Sounds, made here so there is nothing to license ------------------------

def _sound(name: str) -> np.ndarray:
    def times(seconds: float) -> np.ndarray:
        return np.arange(int(seconds * SOUND_RATE)) / SOUND_RATE

    if name == "pop":
        t = times(0.12)
        return 0.5 * np.sin(2 * np.pi * (420 * t + 1800 * t ** 2)) * np.exp(-t * 38)
    if name == "ding":
        t = times(0.9)
        tone = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((1319, 1), (2637, 0.45), (3951, 0.2)))
        return 0.2 * tone * np.exp(-t * 5.5)
    if name == "hit":
        t = times(0.55)
        return 0.75 * np.sin(2 * np.pi * (58 * t + 9 * (1 - np.exp(-t * 14)))) * np.exp(-t * 7.5)
    # whoosh: noise whose tone rises and falls
    t = times(0.45)
    noise = np.random.default_rng(7).normal(size=t.size)
    low = high = 0.0
    out = np.empty_like(t)
    shape = np.sin(np.pi * t / t[-1]) ** 2
    for i, (value, s) in enumerate(zip(noise, shape)):
        speed = 0.03 + 0.22 * s
        low += speed * (value - low)
        high += 0.02 * (low - high)
        out[i] = low - high
    return 0.35 * out / np.abs(out).max() * shape


def write_sounds(path: Path, punches: list[Punch], duration: float) -> None:
    """One WAV as long as the clip, with every effect in its place."""
    track = np.zeros(int(duration * SOUND_RATE) + 1)
    events = [(0.0, "whoosh")] + [(p.start, p.sound) for p in punches if p.start > 0.6]
    made: dict[str, np.ndarray] = {}
    for start, name in events:
        if name not in made:
            made[name] = _sound(name)
        sound = made[name]
        # A whoosh should peak on the word, so it begins a little early.
        begin = max(0, int((start - (0.2 if name == "whoosh" else 0)) * SOUND_RATE))
        part = sound[: max(0, len(track) - begin)]
        track[begin: begin + len(part)] += part
    fade = np.minimum(1, (len(track) - np.arange(len(track))) / 960)
    samples = (np.clip(track * fade, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SOUND_RATE)
        out.writeframes(samples.tobytes())

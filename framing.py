"""Choose what the vertical frame shows, shot by shot, so faces and text are not cut off."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from captions import HEIGHT, WIDTH
from effects import FPS

SMART, FULL, FILL = "Smart", "Full video", "Fill screen"
FRAMINGS = [SMART, FULL, FILL]
MODELS = Path(__file__).resolve().parent / "models"

SMALL = 640           # width of the frames that are analysed
FACE_EVERY = 6        # look for faces every 6th frame, 5 times a second
MIN_SHOT = 4          # frames; anything shorter is a flash, not a shot
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Shot:
    """Frames first..last-1. path holds (frame, left edge) points, where the left edge is a
    share of the video's width. No path means the whole picture is shown. A square crop is shown
    over a blurred background, and has room for more than a full-height one."""
    first: int
    last: int
    path: list[tuple[int, float]] | None = None
    square: bool = False


def analyse(ffmpeg: str, source: Path, start: float, duration: float,
            width: int, height: int) -> list[Shot]:
    """Find the shots in a clip and choose a frame for each one. Returns nothing if it fails."""
    share = (WIDTH / HEIGHT) / (width / height)  # part of the width that a full-height crop keeps
    if share >= 0.97:
        return []  # already vertical, so nothing would be cut from the sides
    try:
        import cv2
    except ImportError:
        return []
    small_height = max(2, round(SMALL * height / width / 2) * 2)
    size = SMALL * small_height * 3
    process = subprocess.Popen(
        [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
         "-i", str(source), "-map", "0:v:0",
         "-vf", f"fps={FPS},scale={SMALL}:{small_height}:flags=area",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
    )
    try:
        find_faces = _face_finder(cv2, small_height)
        find_text = _text_finder(cv2, small_height)
        shots: list[Shot] = []
        first, index, before = 0, 0, None
        faces: list[tuple[int, list]] = []
        texts: list[tuple[float, float]] = []

        def close(last: int) -> None:
            path = _choose(faces, texts, share, first, last, 0.03)
            square = path is None and share * HEIGHT / WIDTH < 0.97
            if square:
                path = _choose(faces, texts, share * HEIGHT / WIDTH, first, last, 0.04)
            shots.append(Shot(first, last, path, square and path is not None))

        while True:
            data = process.stdout.read(size)
            if len(data) < size:
                break
            frame = np.frombuffer(data, np.uint8).reshape(small_height, SMALL, 3)
            now = _signature(cv2, frame)
            if before is not None and index - first >= MIN_SHOT and _is_cut(before, now):
                close(index)
                first, faces, texts = index, [], []
            before = now
            age = index - first
            if age % FACE_EVERY == 2:
                faces.append((index, find_faces(frame)))
            if age == 5 or age % (FPS * 3 // 2) == 24:
                texts += find_text(frame)
            index += 1
        if index > first:
            close(index)
        return _settle(shots)
    except cv2.error:
        return []
    finally:
        process.kill()
        process.stdout.close()
        process.wait()


def _signature(cv2, frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


def _is_cut(before: np.ndarray, now: np.ndarray) -> bool:
    """After a cut the light and dark areas no longer line up. Flashing lights and fast
    movement change the picture too, but leave most of that pattern in place."""
    if np.abs(before - now).mean() < 14:
        return False
    a, b = before.mean(axis=2).ravel(), now.mean(axis=2).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b) < 0.5 * float(np.sqrt((a @ a) * (b @ b)))


def _face_finder(cv2, height: int):
    detector = cv2.FaceDetectorYN.create(
        str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (SMALL, height), 0.75, 0.3, 50)

    def find(frame: np.ndarray) -> list[tuple[float, float]]:
        """Left and right edges of the faces that matter, as shares of the width."""
        found = detector.detect(frame)[1]
        if found is None:
            return []
        biggest = max(f[3] for f in found)
        middle = max(found, key=lambda f: f[3])
        if biggest < 0.22 * height and not 0.25 < (middle[0] + middle[2] / 2) / SMALL < 0.75:
            return []  # a small face at the side is usually a facecam, so keep the game in view
        # People far behind the main person are not worth framing.
        return [(f[0] / SMALL, (f[0] + f[2]) / SMALL) for f in found
                if f[3] >= max(0.5 * biggest, 0.05 * height)]
    return find


def _text_finder(cv2, height: int):
    model = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(
        str(MODELS / "text_detection_en_ppocrv3_2023may.onnx")))
    model.setBinaryThreshold(0.3).setPolygonThreshold(0.6)
    model.setUnclipRatio(1.6).setMaxCandidates(60)
    model.setInputParams(1 / 255 / 0.226, (SMALL, round(height / 32) * 32), (123.7, 116.3, 103.5))

    def find(frame: np.ndarray) -> list[tuple[float, float]]:
        """Left and right edges of text large enough to be meant for the viewer."""
        lines = []
        for box in model.detect(frame)[0]:
            points = np.array(box)
            left, top = points.min(axis=0)
            right, bottom = points.max(axis=0)
            tall, wide = bottom - top, right - left
            if tall >= 0.045 * height and wide >= max(0.12 * SMALL, 2.5 * tall):
                lines.append((left / SMALL, right / SMALL))
        return lines
    return find


def _choose(faces, texts, share: float, first: int, last: int,
            margin: float) -> list[tuple[int, float]] | None:
    """A crop that keeps every important face and all large text, or None if there is none."""
    seen = [(index, min(f[0] for f in found), max(f[1] for f in found))
            for index, found in faces if found]
    if not seen or len(seen) < 0.4 * len(faces):
        return None  # nobody to follow, so show everything
    if np.percentile([right - left for _, left, right in seen], 80) > share - margin:
        return None  # the people are too far apart for one crop

    def edge(center: float) -> float:
        return float(np.clip(center - share / 2, 0, 1 - share))

    def keeps_text(left: float) -> bool:
        return all(a >= left - 0.01 and b <= left + share + 0.01 for a, b in texts)

    # Hold still if one position keeps everyone in view. That looks calmer than following.
    low = float(np.percentile([left for _, left, _ in seen], 5))
    high = float(np.percentile([right for _, _, right in seen], 95))
    if high - low <= share - margin:
        middle = float(np.median([(left + right) / 2 for _, left, right in seen]))
        left = edge(min(max(middle, high + margin / 2 - share / 2), low - margin / 2 + share / 2))
        return [(first, left)] if keeps_text(left) else None

    if texts:
        return None
    times = np.array([index for index, _, _ in seen], float)
    centers = np.array([(left + right) / 2 for _, left, right in seen])
    points = np.arange(first, last + 14, 15)
    smooth = []
    for point in points:
        weight = np.exp(-((times - point) / 12) ** 2 / 2) + 1e-9
        smooth.append(edge(float((weight * centers).sum() / weight.sum())))
    return list(zip(points.tolist(), smooth))


def _settle(shots: list[Shot]) -> list[Shot]:
    """Avoid a quick jump to a crop and back between two full pictures."""
    for before, shot, after in zip(shots, shots[1:], shots[2:]):
        if not before.path and not after.path and shot.last - shot.first < FPS * 0.8:
            shot.path = None
    return shots


def filters(framing: str, shots: list[Shot], source: str, target: str) -> list[str]:
    """FFmpeg filters that turn the source picture into a vertical one."""
    fill = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT}"
    tall = [s for s in shots if s.path and not s.square]
    square = [s for s in shots if s.path and s.square]
    if framing == FILL or (framing == SMART and not shots):
        return [f"{source}{fill},setsar=1{target}"]
    close = f"scale=-2:{HEIGHT},crop={WIDTH}:{HEIGHT}:x='{_crop_position(tall)}':y=0,setsar=1"
    if framing == SMART and len(tall) == len(shots):
        return [f"{source}{close}{target}"]

    # The whole picture over a blurred, darker copy of itself, then the crops on top.
    back = ("scale=270:480:force_original_aspect_ratio=increase,crop=270:480,gblur=sigma=14,"
            f"eq=brightness=-0.12:saturation=1.15,scale={WIDTH}:{HEIGHT}:flags=bilinear,setsar=1")
    front = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:"
             "force_divisible_by=2,setsar=1")
    layers = [(front, "")]
    if framing == SMART and square:
        crop = f"scale=-2:{WIDTH},crop={WIDTH}:{WIDTH}:x='{_crop_position(square)}':y=0,setsar=1"
        layers.append((crop, _during(square)))
    if framing == SMART and tall:
        layers.append((close, _during(tall)))
    count = len(layers)
    parts = [f"{source}split={count + 1}[f]" + "".join(f"[f{i}]" for i in range(count)),
             f"[f]{back}[b0]"]
    for i, (look, when) in enumerate(layers):
        out = target if i == count - 1 else f"[b{i + 1}]"
        parts += [f"[f{i}]{look}[p{i}]", f"[b{i}][p{i}]overlay=(W-w)/2:(H-h)/2{when}{out}"]
    return parts


def _during(shots: list[Shot]) -> str:
    return ":enable='" + "+".join(f"between(n,{s.first},{s.last - 1})" for s in shots) + "'"


def _crop_position(shots: list[Shot]) -> str:
    """The crop's left edge as an FFmpeg expression of the frame number n."""
    pieces = []
    for shot in shots:
        points = shot.path
        if len(points) == 1:
            pieces.append(f"between(n,{shot.first},{shot.last - 1})*{points[0][1]:.4f}")
            continue
        for (a, x), (b, y) in zip(points, points[1:]):
            end = min(b, shot.last) - 1
            if end >= a:
                pieces.append(f"between(n,{a},{end})*({x:.4f}+{(y - x) / (b - a):.6f}*(n-{a}))")
    return f"iw*({'+'.join(pieces) or '0'})"

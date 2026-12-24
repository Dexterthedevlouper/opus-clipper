"""Caption fonts, styles, previews and the .ass subtitle file."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1080, 1920
MARGIN = 70
FONT_FOLDER = Path(__file__).resolve().parent / "fonts"
HOOK_SECONDS = 3.0


@dataclass(frozen=True)
class Font:
    file: str
    family: str   # name inside the font file, which is what FFmpeg looks up
    line: float   # line height / em, because .ass sizes are line heights
    cap: float    # capital letter height / em, so all fonts look equally big
    best_for: str


FONTS = {
    "Montserrat": Font("Montserrat-Black.ttf", "Montserrat Black", 1.562, 0.700, "Any video"),
    "Poppins": Font("Poppins-Black.ttf", "Poppins Black", 1.762, 0.713, "Business, tips"),
    "Anton": Font("Anton-Regular.ttf", "Anton", 1.7334, 0.8594, "Podcasts, news"),
    "Bebas Neue": Font("BebasNeue-Regular.ttf", "Bebas Neue", 1.3, 0.700, "Sport, motivation"),
    "Bangers": Font("Bangers-Regular.ttf", "Bangers", 1.757, 0.721, "Gaming, comedy"),
    "Luckiest Guy": Font("LuckiestGuy-Regular.ttf", "Luckiest Guy", 1.2256, 0.6953, "Funny, reactions"),
    "Titan One": Font("TitanOne-Regular.ttf", "Titan One", 1.145, 0.710, "Playful, vlogs"),
    "Archivo Black": Font("ArchivoBlack-Regular.ttf", "Archivo Black", 1.347, 0.688, "Stories, facts"),
}
DEFAULT_FONT = "Montserrat"
SIZES = {"Small": 50, "Medium": 62, "Large": 78}  # capital letter height in pixels
POSITIONS = ["Lower", "Middle"]
POWER_SCALE = 1.15


@dataclass(frozen=True)
class CaptionStyle:
    font: str = DEFAULT_FONT
    size: str = "Medium"
    text_color: str = "#FFFFFF"
    spoken_color: str = "#FFE500"
    power_color: str = "#3DFF7A"
    position: str = "Lower"
    uppercase: bool = True
    animate: bool = True


@lru_cache(maxsize=64)
def load_font(name: str, cap_height: float) -> ImageFont.FreeTypeFont:
    font = FONTS[name]
    return ImageFont.truetype(str(FONT_FOLDER / font.file), cap_height / font.cap)


def _clean(text: str, uppercase: bool) -> str:
    # Braces and backslashes control .ass files, and caption fonts have no emoji.
    text = text.replace("\\", "/").replace("{", "(").replace("}", ")")
    text = "".join(c for c in text if unicodedata.category(c) not in ("So", "Cs", "Co", "Cc")
                   and c not in "\ufe0f\u20e3")
    text = " ".join(text.split())
    return text.upper() if uppercase else text


def _time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _color(value: str) -> str:
    """#RRGGBB to the BGR order .ass files use."""
    red, green, blue = value[1:3], value[3:5], value[5:7]
    return f"&H{blue}{green}{red}&".upper()


def _right_to_left(group: list[dict]) -> bool:
    """True for captions that are mostly Urdu, Arabic, Hebrew and so on."""
    kinds = [unicodedata.bidirectional(c) for word in group for c in word["text"]]
    return sum(k in ("R", "AL") for k in kinds) > kinds.count("L")


def _word_width(word: dict, font: ImageFont.FreeTypeFont) -> float:
    return font.getlength(word["text"]) * (POWER_SCALE if word["power"] else 1)


def _group(words: list[dict], font: ImageFont.FreeTypeFont) -> list[list[dict]]:
    """Split words into short captions that fit on one line."""
    limit, space = WIDTH - 2 * MARGIN, font.getlength(" ")
    groups: list[list[dict]] = []
    current: list[dict] = []
    width = 0.0
    for word in words:
        size = _word_width(word, font)
        if current:
            pause = word["start"] - current[-1]["end"] > 0.5
            sentence_end = current[-1]["text"][-1:] in ".?!۔؟。"
            if len(current) >= 4 or width + space + size > limit or pause or sentence_end:
                groups.append(current)
                current, width = [], 0.0
        width += size + (space if current else 0)
        current.append(word)
    if current:
        groups.append(current)
    return groups


def build_ass(words: list[dict], duration: float, style: CaptionStyle | None,
              hook: str = "", font_name: str = DEFAULT_FONT) -> str:
    """Build the subtitle file. Word times are seconds from the start of the clip.

    style None means no captions; the hook title is still added, in font_name.
    """
    look = style or CaptionStyle(font=font_name)
    font = FONTS[look.font]
    cap = SIZES[look.size]
    hook = _clean(hook, uppercase=False)
    hook_cap = 48 if len(hook) <= 60 else 40
    alignment, margin_v = (5, 0) if look.position == "Middle" else (2, 480)

    def style_line(name: str, cap_height: float, align: int, vertical: int) -> str:
        size = cap_height / font.cap * font.line
        return (
            f"Style: {name},{font.family},{size:.1f},{_color(look.text_color)[:-1]},&H00FFFFFF,"
            f"&H00000000,&H78000000,0,0,0,0,100,100,0,0,1,{cap_height * 0.1:.1f},"
            f"{cap_height * 0.07:.1f},{align},{MARGIN},{MARGIN},{vertical},1"
        )

    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {WIDTH}", f"PlayResY: {HEIGHT}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style_line("Caption", cap, alignment, margin_v),
        style_line("Hook", hook_cap, 8, 230),
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if hook:
        effect = r"{\fad(120,250)\fscx70\fscy70\t(0,180,\fscx104\fscy104)\t(180,260,\fscx100\fscy100)}"
        lines.append(f"Dialogue: 1,{_time(0)},{_time(min(HOOK_SECONDS, duration))},"
                     f"Hook,,0,0,0,,{effect}{hook}")
    if style is None:
        return "\n".join(lines) + "\n"

    measure = load_font(look.font, cap)
    shown = []
    for word in words:
        text = _clean(word["text"], look.uppercase)
        if text:
            shown.append({**word, "text": text, "power": bool(word.get("power"))})
    groups = _group(shown, measure)
    for g, group in enumerate(groups):
        # Keep the caption up briefly after its last word, but never over the next one.
        group_end = group[-1]["end"] + 0.25
        if g + 1 < len(groups):
            group_end = min(group_end, groups[g + 1][0]["start"])
        group_end = min(group_end, duration)
        total = sum(_word_width(w, measure) for w in group)
        right_to_left = _right_to_left(group)
        fit = min(1.0, (WIDTH - 2 * MARGIN) / total) if len(group) == 1 else 1.0
        for i, word in enumerate(group):
            word_end = group[i + 1]["start"] if i + 1 < len(group) else group_end
            if round(word_end * 100) <= round(word["start"] * 100):
                continue
            parts = []
            for j, other in enumerate(group):
                scale = round(100 * fit * (POWER_SCALE if other["power"] else 1))
                color = (look.spoken_color if j == i else
                         look.power_color if other["power"] else look.text_color)
                tags = rf"\c{_color(color)}"
                if right_to_left:
                    # FFmpeg places differently styled words left to right, but reorders
                    # neighbours that look the same. An invisible difference between
                    # neighbours keeps every word separate, so reversing them is right.
                    tags += rf"\shad{SIZES[look.size] * 0.07 + (j % 2) * 0.05:.2f}"
                if look.animate and i == 0:  # the caption pops in with its first word
                    tags += (rf"\fscx{scale * 0.75:.0f}\fscy{scale * 0.75:.0f}"
                             rf"\t(0,110,\fscx{scale}\fscy{scale})")
                else:
                    tags += rf"\fscx{scale}\fscy{scale}"
                parts.append(f"{{{tags}}}{other['text']}")
            if right_to_left:
                parts.reverse()
            lines.append(f"Dialogue: 0,{_time(word['start'])},{_time(word_end)},Caption,,0,0,0,,"
                         + " ".join(parts))
    return "\n".join(lines) + "\n"


# --- Previews ---------------------------------------------------------------

def _draw_words(draw: ImageDraw.ImageDraw, center: float, baseline: float,
                words: list[tuple[str, str, float]], font_name: str, cap: float) -> None:
    fonts = [load_font(font_name, round(cap * scale, 1)) for _, _, scale in words]
    space = load_font(font_name, cap).getlength(" ")
    widths = [f.getlength(text) for f, (text, _, _) in zip(fonts, words)]
    x = center - (sum(widths) + space * (len(words) - 1)) / 2
    for font, width, (text, color, _) in zip(fonts, widths, words):
        draw.text((x, baseline), text, font=font, fill=color, anchor="ls",
                  stroke_width=max(1, cap * 0.1), stroke_fill="#000000")
        x += width + space


@lru_cache(maxsize=32)
def font_sample(name: str) -> Image.Image:
    """A small picture of one font for the font picker."""
    image = Image.new("RGB", (480, 150), "#2B2F3A")
    _draw_words(ImageDraw.Draw(image), 240, 95,
                [("THIS", "#FFFFFF", 1), ("IS", "#FFFFFF", 1), ("FIRE", "#FFE500", 1)], name, 42)
    return image


@lru_cache(maxsize=16)
def style_preview(style: CaptionStyle, captions: bool, hook: bool) -> Image.Image:
    """A phone-shaped preview of the chosen style."""
    scale = 0.5
    image = Image.linear_gradient("L").resize((int(WIDTH * scale), int(HEIGHT * scale)))
    image = Image.merge("RGB", [image.point(lambda v, a=a, b=b: a + (b - a) * v // 255)
                                for a, b in ((70, 28), (84, 30), (120, 48))])
    draw = ImageDraw.Draw(image)
    if hook:
        for line, y in (("Nobody tells you", 300), ("this about money", 385)):
            _draw_words(draw, WIDTH * scale / 2, y * scale, [(line, style.text_color, 1)],
                        style.font, 48 * scale)
    if captions:
        cap = SIZES[style.size]
        y = (HEIGHT + cap) / 2 if style.position == "Middle" else HEIGHT - 480 - cap * 0.4
        sample = [("Lost", style.text_color, 1), ("$500", style.power_color, POWER_SCALE),
                  ("fast", style.spoken_color, 1)]
        if style.uppercase:
            sample = [(text.upper(), color, size) for text, color, size in sample]
        _draw_words(draw, WIDTH * scale / 2, y * scale, sample, style.font, cap * scale)
    return image

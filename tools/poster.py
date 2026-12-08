"""Synthetic poster lines: the big bold headlines of a social-media image.

The dataset (IDPL-PFOD) only has small newspaper-sized print, so the model used to misread the
headline of a poster: stretched letters ("جنـــگ"), light text on a dark background and clock
times. Those three are what this module adds to the training data; everything else comes from
synth.py. Switch it off with --poster-fraction 0.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DIGITS, MAX_TEXT_LEN, ZWNJ
from imaging import to_tensor
from synth import WORDS, random_digits, usable_fonts
from text import to_visual
import arabic_reshaper

POSTER_SIZES = [36, 44, 52, 60, 72, 88, 104]
TATWEEL = "ـ"          # the stretching character; it is not part of our alphabet
BOLD_FONTS = ("bd.ttf", "b.ttf", "-bold.ttf", "-black.ttf", "-medium.ttf", "-extrabold.ttf",
              "-semibold.ttf", "bdo.ttf", "hemmat.ttf")


def bold_fonts(fonts):
    """The bold ones among the usable fonts (posters are nearly always set in bold)."""
    return [f for f in fonts if f.name.lower().endswith(BOLD_FONTS)] or fonts


def poster_text(rng):
    """A short headline: a few words, sometimes a clock time or a number."""
    parts = [rng.choice(WORDS) for _ in range(rng.randint(2, 4))]
    roll = rng.random()
    if roll < 0.25:         # a clock time, as on a TV banner ("۱۹:۱۰")
        hour = "".join(DIGITS[int(d)] for d in str(rng.randint(0, 23)))
        minute = "".join(DIGITS[int(d)] for d in f"{rng.randint(0, 59):02d}")
        parts.insert(rng.randint(0, len(parts)), f"{hour}:{minute}")
    elif roll < 0.4:
        parts.insert(rng.randint(0, len(parts)), random_digits(rng))
    line = " ".join(parts)
    if rng.random() < 0.3:
        line += rng.choice(["؟", ".", "!", ":"])
    return line[:MAX_TEXT_LEN]


def stretch(shown, rng):
    """Repeat a tatweel inside a word, the way a designer stretches a headline ("جنـــگ").

    The tatweel only joins letters that connect to the left, so it is inserted after one of those.
    It carries no sound and is not in our alphabet, so the target text stays unchanged.
    """
    joins_left = set("بپتثجچحخسشصضطظعغفقکگلمنهیئ")
    spots = [i for i, c in enumerate(shown[:-1]) if c in joins_left and shown[i + 1] != " "]
    if not spots:
        return shown
    i = rng.choice(spots)
    return shown[: i + 1] + TATWEEL * rng.randint(2, 6) + shown[i + 1:]


def _photo_background(shape, rng):
    """Soft light and dark blotches, like the photograph a poster puts its headline on.

    Built from random noise blurred at three sizes: big shapes, medium shadows and fine detail.
    A plain gradient was not enough, and the model used to read the photo itself as letters.
    """
    h, w = shape
    noise = np.random.RandomState(rng.randint(0, 10 ** 6))
    out = np.zeros((h, w), np.float32)
    for cells, strength in ((3, rng.uniform(10, 45)), (9, rng.uniform(5, 25)), (25, rng.uniform(2, 12))):
        small = noise.rand(max(2, h * cells // max(w, 1) + 2), cells).astype(np.float32)
        layer = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        out += (layer - layer.mean()) * strength * 2
    return out


def render_poster(text, font_path, size, rng):
    """Draw `text` the way a poster does: big, bold, often light on a dark or uneven background."""
    shown = to_visual(arabic_reshaper.reshape(text)).replace(ZWNJ, "")
    if rng.random() < 0.45:
        shown = stretch(shown, rng)
    font = ImageFont.truetype(str(font_path), size)
    left, top, right, bottom = font.getbbox(shown)
    pad = max(6, size // 3)
    canvas = Image.new("L", ((right - left) + 2 * pad, (bottom - top) + 2 * pad), 255)
    ImageDraw.Draw(canvas).text((pad - left, pad - top), shown, font=font, fill=0)
    glyphs = np.array(canvas).astype(np.float32)
    if rng.random() < 0.4:      # the soft shadow designers put behind a headline
        shadow = cv2.GaussianBlur(255 - glyphs, (0, 0), max(1.0, size / 12))
        glyphs = np.clip(glyphs - shadow * rng.uniform(0.15, 0.5), 0, 255)
    img = glyphs

    light_on_dark = rng.random() < 0.5
    ink, paper = (rng.uniform(170, 255), rng.uniform(0, 90)) if light_on_dark else \
                 (rng.uniform(0, 80), rng.uniform(170, 255))
    img = paper + (1 - img / 255.0) * (ink - paper)         # recolour: white -> paper, black -> ink

    if rng.random() < 0.8:      # the photo behind the text: soft blotches at several sizes
        img += _photo_background(img.shape, rng) * (0.7 if light_on_dark else 1.0)
    if rng.random() < 0.4:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.5:
        noise = np.random.RandomState(rng.randint(0, 10 ** 6)).normal(0, rng.uniform(2, 10), img.shape)
        img = img + noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    return 255 - img if light_on_dark else img      # the reader sees dark text on light


def random_sample(rng, fonts):
    """One poster training example: (line tensor, target text in visual order)."""
    fonts = bold_fonts(fonts)
    while True:
        text = poster_text(rng)
        try:
            img = render_poster(text, rng.choice(fonts), rng.choice(POSTER_SIZES), rng)
        except cv2.error:
            continue
        if text.strip() and img.ndim == 2 and min(img.shape) >= 4:
            return to_tensor(img), to_visual(text)


if __name__ == "__main__":      # python tools/poster.py  ->  a few example images to look at
    rng = random.Random(0)
    fonts = bold_fonts(usable_fonts())
    for i in range(6):
        text = poster_text(rng)
        cv2.imwrite(f"poster_example_{i}.png", render_poster(text, rng.choice(fonts), rng.choice(POSTER_SIZES), rng))
        print(text)

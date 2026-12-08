"""Synthetic training data: random Persian text rendered with system fonts.

There is no dataset to download. To teach the model something new (more words, other fonts,
other sizes) change words.txt / config.py rather than this file.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import random

import arabic_reshaper
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DIGITS, FONT_DIRS, FONT_FILES, FONT_SIZES, LETTERS, MAX_TEXT_LEN, WORDS_FILE, ZWNJ
from imaging import to_tensor
from text import to_visual

WORDS = WORDS_FILE.read_text(encoding="utf-8").split()
END_MARKS = ["،", ".", "؟", ":", "!"]


def usable_fonts():
    """Fonts from config.FONT_FILES that are installed and really contain the Persian letters."""
    probe = "۵پچژگ"      # a Persian digit and the letters پ چ ژ گ
    fonts = []
    for name in FONT_FILES:
        for folder in FONT_DIRS:
            path = folder / name
            try:
                font = ImageFont.truetype(str(path), 40)
            except OSError:
                continue    # not in this folder
            missing_glyph = bytes(font.getmask("￿"))
            if all(bytes(font.getmask(c)) != missing_glyph for c in probe):
                fonts.append(path)
            break
    return fonts


def random_digits(rng):
    return "".join(rng.choice(DIGITS) for _ in range(rng.randint(1, 9)))


# Letters the model actually gets wrong (measured by aligning its output with the true text).
# Lines that put them next to each other force it to tell them apart instead of guessing.
LOOKALIKES = ["کگ", "بپ", "بی", "تن", "رز", "قف", "جچ", "دذ", "سش", "صض", "هح", "هص", "هع", "ها"]


def lookalike_line(rng):
    """A line built from words that carry a pair of easily confused letters."""
    pair = rng.choice(LOOKALIKES)
    pool = [w for w in WORDS if any(c in w for c in pair)]
    if len(pool) < 2:
        return None
    return " ".join(rng.choice(pool) for _ in range(rng.randint(2, 4)))


def random_text(rng):
    """One random line: real words, random letter strings, numbers, or a mix of words and numbers."""
    if rng.random() < 0.18:
        line = lookalike_line(rng)
        if line:
            return line[:MAX_TEXT_LEN]
    kind = rng.random()
    parts = []
    for _ in range(rng.randint(1, 5)):
        if kind < 0.45:
            parts.append(rng.choice(WORDS))
        elif kind < 0.70:
            parts.append("".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 7))))
        elif kind < 0.85:
            parts.append(random_digits(rng))
        else:
            parts.append(rng.choice(WORDS) if rng.random() < 0.5 else random_digits(rng))
    # Brackets around a word or a number (the model used to read "(" before a digit as a digit)
    for i in range(len(parts)):
        if rng.random() < 0.12:
            parts[i] = "(" + parts[i] + ")"
        elif rng.random() < 0.03:
            parts[i] = "(" + parts[i]
    line = " ".join(parts)
    if line.startswith("(") and rng.random() < 0.3:
        line = line + ")"
    if rng.random() < 0.15:
        line += rng.choice(END_MARKS)
    return line[:MAX_TEXT_LEN]


def _degrade(img, rng):
    """Make the clean rendering look like a scan: small rotation, blur, lower contrast, noise."""
    h, w = img.shape
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5), 1.0)
    img = cv2.warpAffine(img, rotation, (w, h), borderValue=255)
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    black, white = rng.uniform(0, 60), rng.uniform(190, 255)
    img = black + img.astype(np.float32) / 255.0 * (white - black)
    noise = np.random.RandomState(rng.randint(0, 10 ** 6)).normal(0, rng.uniform(0, 12), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def render_line(text, font_path, size, rng=None, augment=True):
    """Draw `text` as a grayscale image (dark text on white)."""
    rng = rng or random.Random()
    # Fonts don't join Arabic-script letters on their own: reshape, then put the line in visual order.
    # The reshaper has already cut the joins at half-spaces; the invisible character itself must not
    # reach the font (some fonts would draw an empty box for it).
    shown = to_visual(arabic_reshaper.reshape(text)).replace(ZWNJ, "")
    font = ImageFont.truetype(str(font_path), size)
    left, top, right, bottom = font.getbbox(shown)
    pad = max(3, size // 4)
    img = Image.new("L", ((right - left) + 2 * pad, (bottom - top) + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - left, pad - top), shown, font=font, fill=0)
    img = np.array(img)
    return _degrade(img, rng) if augment else img


def random_sample(rng, fonts):
    """One training example: (line tensor, target text in visual order)."""
    while True:
        text = random_text(rng)
        try:
            img = render_line(text, rng.choice(fonts), rng.choice(FONT_SIZES), rng)
        except cv2.error:
            continue    # very rarely OpenCV rejects an odd-sized image; just draw another one
        if text.strip() and img.ndim == 2 and min(img.shape) >= 4:
            return to_tensor(img), to_visual(text)

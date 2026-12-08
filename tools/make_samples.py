"""Build the sample page used by evaluate.py: sample_page.png, sample_scan.pdf and the matching
sample_page_truth.txt. Run it in the folder where the files should be written.

Lines are (text, index into usable_fonts(), font size). Edit LINES to make a different test page.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import random

import cv2
import numpy as np
from PIL import Image

from synth import render_line, usable_fonts

LINES = [
    ("به نام خدا", 1, 56),
    ("این یک نمونه برای تست تشخیص متن فارسی است", 0, 32),
    ("شماره تلفن ۰۹۱۲۳۴۵۶۷۸۹ و کد ۱۴۰۴", 2, 28),
    ("اعداد فارسی: ۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹", 6, 24),
    ("دانشگاه تهران سال ۱۳۹۸ نمره ۱۸", 4, 20),
    ("پروژه تشخیص حروف و کلمات و اعداد", 8, 16),
    ("متن کوچک با اندازه فونت دوازده", 0, 12),
]
MARGIN = 60


def main():
    fonts = usable_fonts()
    rng = random.Random(5)
    lines = [render_line(text, fonts[i % len(fonts)], size, rng, augment=False) for text, i, size in LINES]

    width = max(img.shape[1] for img in lines) + 2 * MARGIN
    height = sum(img.shape[0] for img in lines) + MARGIN * (len(lines) + 1)
    page = np.full((height, width), 255, np.uint8)
    y = MARGIN
    for img in lines:
        page[y:y + img.shape[0], width - MARGIN - img.shape[1]: width - MARGIN] = img   # right-aligned, like Persian text
        y += img.shape[0] + MARGIN

    # a little blur and noise so it looks scanned
    page = cv2.GaussianBlur(page, (3, 3), 0)
    noise = np.random.RandomState(0).normal(0, 4, page.shape)
    page = np.clip(page.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite("sample_page.png", page)
    Image.fromarray(page).convert("RGB").save("sample_scan.pdf", resolution=150)
    with open("sample_page_truth.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text for text, _, _ in LINES))
    print("wrote sample_page.png, sample_scan.pdf, sample_page_truth.txt", page.shape)


if __name__ == "__main__":
    main()

"""Real training lines from the public IDPL-PFOD dataset (see idpl.py for the dataset and its split)."""
import _src  # noqa: F401  (adds ../src to the import path)
import zipfile

import cv2
import numpy as np

from config import MAX_LINE_WIDTH
from degrade import degrade, rotate
from idpl import clean_truth, load_index, only_alphabet, read_image, split_of
from imaging import split_lines, to_tensor
from text import to_visual


def crop_line(gray):
    """The text of an image cut out tightly (the biggest piece if noise made several)."""
    lines = split_lines(gray)
    return max(lines, key=lambda line: line.size) if lines else None


def augment_crop(gray, rng):
    """Random changes so the model does not just memorise the training images.

    Part of the time the line also gets the damage of a bad scan or phone photo (degrade.py).
    """
    h, w = gray.shape
    if rng.random() < 0.5:      # a little wider or narrower, as if the font were different
        gray = cv2.resize(gray, (max(8, int(w * rng.uniform(0.9, 1.1))), h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:      # slightly crooked line
        gray = rotate(gray, rng.uniform(-1.5, 1.5))
    if rng.random() < 0.4:      # bad scan: low resolution, shadow, JPEG, noise ...
        return degrade(gray, rng)
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    if rng.random() < 0.3:
        noise = np.random.RandomState(rng.randint(0, 10 ** 6)).normal(0, rng.uniform(2, 8), gray.shape)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:      # lower contrast
        black, white = rng.uniform(0, 40), rng.uniform(200, 255)
        gray = (black + gray.astype(np.float32) / 255.0 * (white - black)).astype(np.uint8)
    return gray


def samples(zip_path, split, rng, forever=True, augment=False):
    """Yield (line tensor, target text in visual order) for one split of the dataset."""
    with zipfile.ZipFile(zip_path) as z:
        rows = [r for r in load_index(z) if split_of(r) == split]
        while True:
            order = rows[:]
            rng.shuffle(order)
            for row in order:
                crop = crop_line(read_image(z, row["path"]))
                text = only_alphabet(clean_truth(row["true text"]))
                if crop is None or not text:
                    continue
                if augment:
                    crop = augment_crop(crop, rng)
                yield to_tensor(crop, MAX_LINE_WIDTH), to_visual(text)
            if not forever:
                return

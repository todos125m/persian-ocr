"""Make clean images look like a bad scan or a phone photo.

Used to test how the OCR copes with real-world conditions (eval_dataset.py --degrade) and to
train it for them (realdata.py). Everything is random, so pass a seeded random.Random for
repeatable results.
"""
import random

import cv2
import numpy as np


def rotate(gray, angle):
    """Rotate by `angle` degrees (a crooked page); the new corners are filled with the paper colour."""
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    paper = int(np.median(gray))
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)


def degrade(gray, rng=None):
    """Random mix of: low resolution, blur, uneven light, low contrast, noise, JPEG compression."""
    rng = rng or random.Random()
    h, w = gray.shape
    img = gray.astype(np.float32)

    if rng.random() < 0.5:                      # lower resolution, as from a far or small camera
        s = rng.uniform(0.5, 0.85)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:                      # out of focus
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.6:                      # shadow / uneven light: a smooth brightness slope
        across = np.linspace(rng.uniform(0.65, 1.0), rng.uniform(0.65, 1.0), w, dtype=np.float32)[None, :]
        down = np.linspace(rng.uniform(0.8, 1.0), rng.uniform(0.8, 1.0), h, dtype=np.float32)[:, None]
        img = img * across * down
    if rng.random() < 0.5:                      # washed-out print
        black, white = rng.uniform(0, 50), rng.uniform(190, 255)
        img = black + img / 255.0 * (white - black)
    if rng.random() < 0.6:                      # sensor noise
        noise = np.random.RandomState(rng.randint(0, 10 ** 6)).normal(0, rng.uniform(2, 10), img.shape)
        img = img + noise
    img = np.clip(img, 0, 255).astype(np.uint8)

    if rng.random() < 0.6:                      # JPEG artefacts
        quality = rng.randint(25, 75)
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            img = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return img

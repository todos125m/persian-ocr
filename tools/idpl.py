"""Reading the public IDPL-PFOD dataset (printed Farsi text lines) straight from its zip file.

Dataset: Hosseini et al., "IDPL-PFOD: An Image Dataset of Printed Farsi Text for OCR Research", 2021.
30,138 images of one line each, with the true text in INFO.csv.

Only cv2/numpy and the standard library are used here, so the benchmark scripts can import it
from any virtual environment.

The images are split by their number so that no line is ever used for both training and testing:
    number % 10 == 0  -> test   (only used for the final numbers)
    number % 10 == 5  -> val    (used while training to pick the best weights)
    everything else   -> train
"""
import _src  # noqa: F401  (adds ../src to the import path)
import csv
import io
import re

import cv2
import numpy as np

from config import ALPHABET
from metrics import normalize


def clean_truth(text, keep_zwnj=True):
    """Make text comparable: Persian letters and digits, single spaces.

    The half-space (zero-width non-joiner) is kept, because the model writes it. Engines that cannot
    write it are compared with keep_zwnj=False, which removes it.
    """
    if not keep_zwnj:
        text = text.replace("‌", "")
    return " ".join(normalize(text).split())


def only_alphabet(text):
    """Drop the few characters (Latin letters etc.) that our model cannot output."""
    return " ".join("".join(c for c in text if c in ALPHABET).split())


def split_of(row):
    n = int(row["Name of Image"]) % 10
    return "test" if n == 0 else "val" if n == 5 else "train"


def load_index(z):
    """Rows of INFO.csv (z is an open zipfile.ZipFile), each with the path of its image inside the zip."""
    csv_name = next(n for n in z.namelist() if n.lower().endswith("info.csv"))
    rows = list(csv.DictReader(io.StringIO(z.read(csv_name).decode("utf-8-sig"))))
    paths = {}
    for name in z.namelist():
        if name.lower().endswith(".tif"):
            paths[int(re.sub(r"\D", "", name.rsplit("/", 1)[-1]))] = name
    for row in rows:
        row["path"] = paths.get(int(row["Name of Image"]))
    return [r for r in rows if r["path"]]


def read_image(z, path):
    """One image of the zip as a grayscale array."""
    return cv2.imdecode(np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_GRAYSCALE)

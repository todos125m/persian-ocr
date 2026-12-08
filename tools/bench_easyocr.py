"""Compare EasyOCR (Persian) with our model on the sample page.

    pip install easyocr      (downloads its models the first time it runs)
"""
import _src  # noqa: F401  (adds ../src to the import path)
import sys

import easyocr

from config import ROOT
from metrics import lines_from_boxes, report

image = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples" / "sample_page.png")
reader = easyocr.Reader(["fa"], gpu=False, model_storage_directory=str(ROOT / "easyocr_models"))

boxes = []
for corners, text, _confidence in reader.readtext(image):
    y_center = sum(p[1] for p in corners) / 4
    right_edge = max(p[0] for p in corners)
    boxes.append((y_center, right_edge, text))

with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
    truth = f.read().split("\n")

report(truth, lines_from_boxes(boxes), name="EASYOCR", align="closest")

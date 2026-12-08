"""Compare PaddleOCR (arabic/Persian model) with our model on the sample page.

    pip install paddlepaddle paddleocr

Models are cached in ./paddle_cache. oneDNN is switched off because the CPU build of
Paddle 3 crashes with it on Windows.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import os
import sys

from config import ROOT

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "paddle_cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR  # noqa: E402  (must come after the environment variables)

from metrics import lines_from_boxes, report  # noqa: E402

image = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples" / "sample_page.png")
ocr = PaddleOCR(lang="fa", use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, enable_mkldnn=False)
result = ocr.predict(image)[0]

boxes = []
for polygon, text in zip(result["rec_polys"], result["rec_texts"]):
    y_center = sum(p[1] for p in polygon) / len(polygon)
    right_edge = max(p[0] for p in polygon)
    boxes.append((y_center, right_edge, text))

with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
    truth = f.read().split("\n")

report(truth, lines_from_boxes(boxes), name="PADDLEOCR", align="closest")

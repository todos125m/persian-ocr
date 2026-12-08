"""Compare Tesseract (Persian) with our model on the sample page.

Needs Tesseract installed and fas.traineddata in ./tessdata (or set TESSDATA_PREFIX).
Path of the program: TESSERACT_EXE, default is the usual Windows install location.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import os
import subprocess
import sys

from config import ROOT
from metrics import report

TESSERACT = os.environ.get("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
env = dict(os.environ, TESSDATA_PREFIX=os.environ.get("TESSDATA_PREFIX", str(ROOT / "tessdata")))

image = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples" / "sample_page.png")
# --psm 6: treat the page as one block of text
output = subprocess.run([TESSERACT, image, "stdout", "-l", "fas", "--psm", "6"],
                        capture_output=True, env=env).stdout.decode("utf-8", "replace")
predicted = [line for line in output.splitlines() if line.strip()]
with open(ROOT / "samples" / "sample_page_truth.txt", encoding="utf-8") as f:
    truth = f.read().split("\n")

report(truth, predicted, name="TESSERACT", align="closest")

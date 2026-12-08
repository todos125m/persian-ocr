"""Run the OCR on the sample page and compare it with the known text.

    python evaluate.py                       # sample_page.png against sample_page_truth.txt
    python evaluate.py other.png other_truth.txt

The truth file has one text line per line of the image.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import sys

from config import ROOT
from metrics import report
from ocr import PersianOCR


def main():
    # Persian output must survive a redirected Windows console
    sys.stdout.reconfigure(encoding="utf-8")
    image = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples" / "sample_page.png")
    truth_file = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "samples" / "sample_page_truth.txt")
    with open(truth_file, encoding="utf-8") as f:
        truth = f.read().split("\n")
    predicted = PersianOCR().read_file(image).split("\n")
    report(truth, predicted)


if __name__ == "__main__":
    main()

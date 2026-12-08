"""Compare OCR engines on the same random lines of the IDPL-PFOD test part.

    python bench_dataset.py IDPL-PFOD.zip --engine ours
    python bench_dataset.py IDPL-PFOD.zip --engine tesseract --n 150
    python bench_dataset.py IDPL-PFOD.zip --engine easyocr      (needs: pip install easyocr)
    python bench_dataset.py IDPL-PFOD.zip --engine paddle       (needs: pip install paddlepaddle paddleocr)

Every engine gets the same lines (same --n and --seed) and the same scoring: predicted and true
text are cleaned the same way (see idpl.clean_truth) and ALL characters of the true text count.
The images are single lines, so Tesseract is run in single-line mode (psm 7).
"""
import _src  # noqa: F401  (adds ../src to the import path)
import argparse
import os
import random
import subprocess
import tempfile
import time
import zipfile

import cv2

from config import ROOT
from idpl import clean_truth, load_index, read_image, split_of
from metrics import cer_wer, lines_from_boxes


def make_ours(args):
    from ocr import PersianOCR
    ocr = PersianOCR(args.weights) if args.weights else PersianOCR()
    return lambda gray: ocr.read_page(gray)


def make_tesseract(args):
    exe = os.environ.get("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    env = dict(os.environ, TESSDATA_PREFIX=os.environ.get("TESSDATA_PREFIX", str(ROOT / "tessdata")))
    tmp = tempfile.mkdtemp()

    def read(gray):
        path = os.path.join(tmp, "line.png")
        cv2.imwrite(path, gray)
        out = subprocess.run([exe, path, "stdout", "-l", "fas", "--psm", "7"], capture_output=True, env=env)
        return out.stdout.decode("utf-8", "replace")
    return read


def make_easyocr(args):
    import easyocr
    reader = easyocr.Reader(["fa"], gpu=False, model_storage_directory=str(ROOT / "easyocr_models"))

    def read(gray):
        boxes = [(sum(p[1] for p in c) / 4, max(p[0] for p in c), t) for c, t, _ in reader.readtext(gray)]
        return " ".join(lines_from_boxes(boxes))
    return read


def make_paddle(args):
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "paddle_cache"))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="fa", use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, enable_mkldnn=False)

    def read(gray):
        result = ocr.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))[0]
        boxes = [(sum(p[1] for p in poly) / len(poly), max(p[0] for p in poly), t)
                 for poly, t in zip(result["rec_polys"], result["rec_texts"])]
        return " ".join(lines_from_boxes(boxes))
    return read


ENGINES = {"ours": make_ours, "tesseract": make_tesseract, "easyocr": make_easyocr, "paddle": make_paddle}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip_path")
    parser.add_argument("--engine", required=True, choices=ENGINES)
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", help="weights file for --engine ours")
    args = parser.parse_args()

    read = ENGINES[args.engine](args)
    with zipfile.ZipFile(args.zip_path) as z:
        rows = [r for r in load_index(z) if split_of(r) == "test"]
        sample = random.Random(args.seed).sample(rows, args.n)
        pairs, start = [], time.time()
        for row in sample:
            # half-spaces are removed for everyone: most engines cannot write them
            predicted = clean_truth(read(read_image(z, row["path"])), keep_zwnj=False)
            pairs.append((predicted, clean_truth(row["true text"], keep_zwnj=False)))
    cer, wer = cer_wer(pairs)
    seconds = (time.time() - start) / len(sample)
    print(f"{args.engine.upper():<10} n={len(sample)}  CER {cer:.1%}   WER {wer:.1%}   {seconds:.2f} s/line")
    print(f"  e.g. truth: {pairs[0][1]}\n       pred : {pairs[0][0]}")


if __name__ == "__main__":
    main()

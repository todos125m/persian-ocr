"""Where do the errors come from? Align what the model wrote with the true text and count.

    python tools/error_analysis.py IDPL-PFOD.zip --n 400              # lines of the public dataset
    python tools/error_analysis.py --images posters --truth truths    # your own pictures

For your own pictures, `--images` is a folder of .jpg/.png files and `--truth` a folder with a .txt
of the same name for each (one line of true text per line in the picture). Half-spaces are counted
as spaces here, so the numbers differ a little from eval_dataset.py.

The report says how much of the error is a wrong letter, a letter too many, or a letter too few,
and which letters are mistaken for which. This is what showed that "ه" read as "ح" or "ص" was the
biggest single poster error, and that the dataset errors are mostly pairs that differ only by their
dots (ب/ی، ر/ز، ت/ن، ک/گ، ق/ف). tools/words.txt and synth.lookalike_line were built from it.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import argparse
import collections
import difflib
import random
import sys
import zipfile
from pathlib import Path

from idpl import clean_truth, load_index, read_image, split_of
from metrics import normalize
from ocr import PersianOCR

ZWNJ = "‌"


def flat(text):
    """One line, normalised, half-spaces as spaces: the same for prediction and truth."""
    return " ".join(normalize(text).replace(ZWNJ, " ").split())


def tally(pairs):
    """(substitutions, extra runs, missing runs, characters of truth) over (prediction, truth) pairs."""
    wrong, extra, missing, total = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for pred, truth in pairs:
        total += len(truth)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pred, truth, autojunk=False).get_opcodes():
            if tag == "replace":
                width = max(i2 - i1, j2 - j1)
                for got, wanted in zip(pred[i1:i2].ljust(width), truth[j1:j2].ljust(width)):
                    wrong[(wanted, got)] += 1
            elif tag == "delete":        # the model wrote something that is not there
                extra[pred[i1:i2]] += 1
            elif tag == "insert":        # the model missed something
                missing[truth[j1:j2]] += 1
    return wrong, extra, missing, total


def report(name, pairs, top=14):
    wrong, extra, missing, total = tally(pairs)
    w, e, m = sum(wrong.values()), sum(extra.values()), sum(missing.values())
    print(f"\n===== {name}  ({len(pairs)} items, {total} characters of true text)")
    if not total:
        return
    print(f"  wrong letter : {w:5d}  ({w / total:5.1%})")
    print(f"  extra        : {e:5d}  ({e / total:5.1%}, in {len(extra)} places)")
    print(f"  missing      : {m:5d}  ({m / total:5.1%}, in {len(missing)} places)")
    print("  most common confusions (true -> model):")
    for (wanted, got), n in wrong.most_common(top):
        print(f"      {wanted!r:>6} -> {got!r:<6} {n:4d}")
    print("  most often missed:", ", ".join(f"{k!r}×{v}" for k, v in missing.most_common(6)))
    print("  most often added :", ", ".join(f"{k!r}×{v}" for k, v in extra.most_common(6)))


def dataset_pairs(ocr, zip_path, n, seed):
    with zipfile.ZipFile(zip_path) as z:
        rows = [r for r in load_index(z) if split_of(r) == "test"]
        random.Random(seed).shuffle(rows)
        return [(flat(ocr.read_page(read_image(z, r["path"]))), flat(clean_truth(r["true text"])))
                for r in rows[:n]]


def picture_pairs(ocr, images, truths):
    pairs = []
    for image in sorted(Path(images).iterdir()):
        if image.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
            continue
        truth = Path(truths) / (image.stem + ".txt")
        if not truth.exists():
            print(f"  (no truth for {image.name}, skipped)", file=sys.stderr)
            continue
        pairs.append((flat(ocr.read_file(str(image))), flat(truth.read_text(encoding="utf-8"))))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip_path", nargs="?", help="IDPL-PFOD.zip (test part is used)")
    parser.add_argument("--n", type=int, default=400, help="how many dataset lines")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", help="folder of pictures to analyse instead of the dataset")
    parser.add_argument("--truth", help="folder with one .txt per picture")
    parser.add_argument("--weights", help="other weights than model/ocr_fa.pt")
    parser.add_argument("--engine", choices=["own", "auto", "vlm"], default="own")
    args = parser.parse_args()
    if not args.zip_path and not args.images:
        parser.error("give IDPL-PFOD.zip, or --images and --truth")

    ocr = PersianOCR(args.weights, engine=args.engine) if args.weights else PersianOCR(engine=args.engine)
    if args.images:
        report(f"pictures in {args.images}", picture_pairs(ocr, args.images, args.truth or args.images))
    if args.zip_path:
        report(f"dataset, {args.n} test lines", dataset_pairs(ocr, args.zip_path, args.n, args.seed))


if __name__ == "__main__":
    main()

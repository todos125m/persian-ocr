"""Evaluate the OCR on the public IDPL-PFOD dataset (30,138 images of printed Farsi text lines).

    python eval_dataset.py path/to/IDPL-PFOD.zip
    python eval_dataset.py path/to/IDPL-PFOD.zip --n 1000 --seed 1 --weights my_model.pt

Images are read straight from the zip. By default only the held-out "test" part is used (see
realdata.py); a random sample of it is tested because the whole thing takes a while on CPU.
Two numbers are printed:
  all characters   every character of the true text counts, also those the model cannot output
  model alphabet   characters outside config.ALPHABET are dropped from the true text first, so it
                   measures how well the model reads what it is able to read
Dataset: Hosseini et al., "IDPL-PFOD: An Image Dataset of Printed Farsi Text for OCR Research", 2021.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import argparse
import collections
import random
import zipfile

from config import ALPHABET, DIGITS, LETTERS, MAX_LINE_WIDTH, WEIGHTS, ZWNJ
from degrade import degrade
from metrics import cer_wer, edit_distance
from ocr import PersianOCR
from idpl import clean_truth, load_index, only_alphabet, read_image, split_of
from lexicon import Corrector, vocab_from_texts


def print_groups(title, results):
    groups = collections.defaultdict(list)
    for key, pair in results:
        groups[key].append(pair)
    print(f"\n{title}")
    numeric = all(str(k).isdigit() for k in groups)
    for key, pairs in sorted(groups.items(), key=lambda kv: int(kv[0]) if numeric else kv[0]):
        cer, wer = cer_wer(pairs)
        print(f"  {key:<20} n={len(pairs):<4} CER {cer:6.1%}   WER {wer:6.1%}")


def rate_for(pairs, keep):
    """Character error rate looking only at the characters in `keep` (e.g. only the digits).

    Returns (rate, number of such characters in the true text). The other characters are removed
    from both texts first, so this says how well those characters were read, in order.
    """
    errors = total = 0
    for predicted, truth in pairs:
        p = [c for c in predicted if c in keep]
        t = [c for c in truth if c in keep]
        errors += edit_distance(p, t)
        total += len(t)
    return errors / max(total, 1), total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip_path")
    parser.add_argument("--n", type=int, default=600, help="how many random lines to test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    parser.add_argument("--background", help='only images whose background kind contains this text, e.g. "s&p"')
    parser.add_argument("--correct", type=int, metavar="MIN_COUNT",
                        help="spelling correction with a word list built from the TRAIN part of the dataset; "
                             "a correction must occur at least MIN_COUNT times there")
    parser.add_argument("--ignore-zwnj", action="store_true",
                        help="remove half-spaces from the true text and the prediction before comparing")
    parser.add_argument("--degrade", action="store_true",
                        help="make every test image look like a bad scan / phone photo first (degrade.py)")
    parser.add_argument("--weights", default=str(WEIGHTS))
    parser.add_argument("--max-width", type=int, default=MAX_LINE_WIDTH, help="see PersianOCR")
    parser.add_argument("--show", type=int, default=5, help="how many example lines to print")
    args = parser.parse_args()

    corrector = None
    with zipfile.ZipFile(args.zip_path) as z:
        if args.correct:      # the word list never sees the test (or val) lines
            train_texts = [only_alphabet(clean_truth(r["true text"])) for r in load_index(z) if split_of(r) == "train"]
            corrector = Corrector(vocab_from_texts(train_texts), min_count=args.correct)
    ocr = PersianOCR(args.weights, args.max_width, corrector)
    with zipfile.ZipFile(args.zip_path) as z:
        rows = [r for r in load_index(z) if args.split == "all" or split_of(r) == args.split]
        if args.background:
            rows = [r for r in rows if args.background.lower() in r["kind of Background"].lower()]
        sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
        print(f"{len(rows)} images in the '{args.split}' part, testing {len(sample)} random ones "
              f"(seed {args.seed}, max width {args.max_width})")

        all_pairs, in_pairs, by_font, by_background, by_size, examples = [], [], [], [], [], []
        outside = total = 0
        for row in sample:
            truth = clean_truth(row["true text"], keep_zwnj=not args.ignore_zwnj)
            # same path as the demo: find the text inside the image, crop it, read it
            image = read_image(z, row["path"])
            if args.degrade:    # the same random damage for the same image on every run
                image = degrade(image, random.Random(int(row["Name of Image"])))
            predicted = " ".join(ocr.read_page(image).split())
            if args.ignore_zwnj:
                predicted = predicted.replace(ZWNJ, "")
            kept = only_alphabet(truth)
            outside += sum(c not in ALPHABET for c in truth)
            total += len(truth)
            all_pairs.append((predicted, truth))
            in_pairs.append((predicted, kept))
            by_font.append((row["kind of Font"], (predicted, kept)))
            by_background.append((row["kind of Background"], (predicted, kept)))
            by_size.append((row["kind of Font size"], (predicted, kept)))
            examples.append((row["kind of Font"], truth, predicted))

    cer_all, wer_all = cer_wer(all_pairs)
    cer_in, wer_in = cer_wer(in_pairs)
    print(f"\ncharacters in the true text that the model cannot output: {outside / total:.1%}")
    print(f"all characters  : CER {cer_all:.1%}   WER {wer_all:.1%}")
    print(f"model alphabet  : CER {cer_in:.1%}   WER {wer_in:.1%}")
    letters_rate, letters_n = rate_for(in_pairs, set(LETTERS))
    digits_rate, digits_n = rate_for(in_pairs, set(DIGITS))
    print(f"letters only    : CER {letters_rate:.1%}   ({letters_n} letters in the true text)")
    print(f"Persian digits  : CER {digits_rate:.1%}   ({digits_n} digits in the true text)")
    zwnj_rate, zwnj_n = rate_for(in_pairs, {ZWNJ})
    print(f"half-space      : error {zwnj_rate:.1%}   ({zwnj_n} half-spaces in the true text)")
    print_groups("by font size (model alphabet):", by_size)
    print_groups("by font (model alphabet):", by_font)
    print_groups("by background (model alphabet):", by_background)
    print("\nexamples:")
    for font, truth, predicted in examples[:args.show]:
        print(f"  [{font}]\n  truth: {truth}\n  pred : {predicted}\n")


if __name__ == "__main__":
    main()

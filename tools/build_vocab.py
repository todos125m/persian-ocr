"""Build vocab.txt, the word list used by `python demo.py --spell`.

    python build_vocab.py IDPL-PFOD.zip

The words (with how often they occur) come from the TRAIN part of the IDPL-PFOD dataset plus the
common words of words.txt. Only word counts are written, no sentences. The test part is never used.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import sys
import zipfile

from idpl import clean_truth, load_index, only_alphabet, split_of
from lexicon import VOCAB_FILE, save_vocab, vocab_from_texts


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    with zipfile.ZipFile(sys.argv[1]) as z:
        texts = [only_alphabet(clean_truth(r["true text"])) for r in load_index(z) if split_of(r) == "train"]
    counts = vocab_from_texts(texts)
    save_vocab(counts, min_count=2)
    kept = sum(1 for c in counts.values() if c >= 2)
    print(f"{kept} words written to {VOCAB_FILE}")


if __name__ == "__main__":
    main()

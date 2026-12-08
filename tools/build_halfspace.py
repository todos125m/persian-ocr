"""Build model/halfspace.txt: the words with a half-space that occur in the training texts.

    python tools/build_halfspace.py IDPL-PFOD.zip

Used by src/halfspace.py on whole pages. Only the training part of the dataset is read.
"""
import _src  # noqa: F401  (adds ../src to the import path)
import sys
import zipfile
from collections import Counter

from config import WORDS_FILE, ZWNJ
from halfspace import HALF_SPACE_FILE, _core
from idpl import clean_truth, load_index, split_of

if __name__ == "__main__":
    counts = Counter()
    with zipfile.ZipFile(sys.argv[1]) as z:
        for row in load_index(z):
            if split_of(row) == "train":
                for token in clean_truth(row["true text"]).split():
                    start, end = _core(token)
                    if ZWNJ in token[start:end]:
                        counts[token[start:end]] += 1
    for word in WORDS_FILE.read_text(encoding="utf-8").split():
        if ZWNJ in word:
            counts[word] = max(counts[word], 1000)
    with open(HALF_SPACE_FILE, "w", encoding="utf-8", newline="\n") as f:
        for word, n in counts.most_common():
            if n >= 2:
                f.write(f"{word}\t{n}\n")
    print(f"{sum(n >= 2 for n in counts.values())} words written to {HALF_SPACE_FILE}")

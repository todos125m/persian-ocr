"""Spelling correction of the OCR output with a word list (optional).

A word the model wrote that is not in the list is replaced by the most frequent list word that is
one edit away (one letter changed, added, removed or two swapped). Words with digits, very short
words and words that are already in the list are left alone.

The word list is a text file with "word<TAB>count" per line (see build_vocab.py).
"""
from collections import Counter

from config import LETTERS, PUNCTUATION, ROOT, WORDS_FILE

VOCAB_FILE = ROOT / "model" / "vocab.txt"
GENERIC_WORD_COUNT = 1000   # words.txt are common words: protect them and prefer them as corrections


def split_token(token):
    """'(کتاب،' -> ('(', 'کتاب', '،'): punctuation at the ends is not part of the word."""
    lead = trail = ""
    while token and token[0] in PUNCTUATION:
        lead, token = lead + token[0], token[1:]
    while token and token[-1] in PUNCTUATION:
        trail, token = token[-1] + trail, token[:-1]
    return lead, token, trail


def count_words(texts):
    counts = Counter()
    for text in texts:
        for token in text.split():
            word = split_token(token)[1]
            if word and all(c in LETTERS for c in word):
                counts[word] += 1
    return counts


def vocab_from_texts(texts):
    """Word counts of `texts`, plus the common words of words.txt."""
    counts = count_words(texts)
    for word in WORDS_FILE.read_text(encoding="utf-8").split():
        counts[word] = max(counts[word], GENERIC_WORD_COUNT)
    return counts


def load_vocab(path=VOCAB_FILE):
    counts = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, count = line.rstrip("\n").partition("\t")
            if word:
                counts[word] = int(count or 1)
    return counts


def save_vocab(counts, path=VOCAB_FILE, min_count=2):
    with open(path, "w", encoding="utf-8") as f:
        for word, count in counts.most_common():
            if count >= min_count:
                f.write(f"{word}\t{count}\n")


def edits1(word):
    """All strings one edit away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    result = set()
    for left, right in splits:
        if right:
            result.add(left + right[1:])                                    # one letter removed
            result.update(left + c + right[1:] for c in LETTERS)            # one letter changed
        if len(right) > 1:
            result.add(left + right[1] + right[0] + right[2:])              # two letters swapped
        result.update(left + c + right for c in LETTERS)                    # one letter added
    result.discard(word)
    return result


class Corrector:
    def __init__(self, vocab, min_count=3, min_len=3):
        """vocab: word -> count. A correction must have at least `min_count` occurrences."""
        self.vocab, self.min_count, self.min_len = vocab, min_count, min_len

    def fix_word(self, word):
        if len(word) < self.min_len or word in self.vocab or not all(c in LETTERS for c in word):
            return word
        candidates = [w for w in edits1(word) if self.vocab.get(w, 0) >= self.min_count]
        # most frequent candidate; the word itself breaks ties so the result is the same on every run
        return max(candidates, key=lambda w: (self.vocab[w], w)) if candidates else word

    def fix_text(self, text):
        fixed = []
        for token in text.split(" "):
            lead, word, trail = split_token(token)
            fixed.append(lead + self.fix_word(word) + trail)
        return " ".join(fixed)

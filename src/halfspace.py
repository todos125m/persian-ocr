"""Half-space or space? A fix-up for what the model writes between two parts of a word.

On big bold text (posters) the model often writes a half-space where there is a normal space, which
glues the words together ("شکست‌ترامپ"). A half-space is only kept if the word with it is a known
one (model/halfspace.txt: words with a half-space that occur in the training texts, plus the
words of tools/words.txt); otherwise it becomes a space.
"""
from config import PUNCTUATION, ROOT, ZWNJ

HALF_SPACE_FILE = ROOT / "model" / "halfspace.txt"

# Parts that are written with a half-space in any word: verb prefixes and endings of nouns/verbs.
PREFIXES = {"می", "نمی", "بی"}
SUFFIXES = {"ها", "های", "ای", "ام", "ات", "اش", "ایم", "اید", "اند", "مان", "تان", "شان", "تر", "ترین"}


def load_words(path=HALF_SPACE_FILE):
    with open(path, encoding="utf-8") as f:
        return {line.split("\t")[0] for line in f if ZWNJ in line}


def _core(token):
    start, end = 0, len(token)
    while start < end and token[start] in PUNCTUATION:
        start += 1
    while end > start and token[end - 1] in PUNCTUATION:
        end -= 1
    return start, end


def fix_text(text, known):
    """Keep a half-space only inside known words; elsewhere replace it with a space."""
    out = []
    for token in text.split(" "):
        if ZWNJ in token:
            start, end = _core(token)
            word = token[start:end]
            parts = word.split(ZWNJ)
            if word not in known and parts[0] not in PREFIXES and parts[-1] not in SUFFIXES:
                token = token.replace(ZWNJ, " ")
        out.append(token)
    return " ".join(out)

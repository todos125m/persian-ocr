"""PersianOCR: image / PDF in, text out."""
from difflib import SequenceMatcher

import cv2
import torch

from config import HALF_SPACE_FIX, MAX_LINE_WIDTH, MIN_CONFIDENCE, SURE_CONFIDENCE, WEIGHTS
import halfspace
import vlm
from imaging import (cut_long_line, load_pages, looks_like_a_poster, normalize_polarity,
                     split_line_candidates, split_lines, to_tensor)
from model import decode_with_confidence, load_model
from text import to_logical


UNSURE = 0.6            # a character the model is less sure of than this is a guess
UNSURE_RUN = 3          # ...and three guesses in a row at the edge of a line are not text


def _strip_unsure_ends(chars, confidences):
    """Drop a run of unsure characters at either end of a line.

    On a poster the box around a line of text often reaches into the photograph beside it, and the
    model turns that corner of the photo into letters. Those invented letters sit at one end and
    carry low probabilities, while real text in the middle does not, so the ends are trimmed.
    """
    start, end = 0, len(chars)
    while start < end:
        run = 0
        while start + run < end and confidences[start + run] < UNSURE:
            run += 1
        if run < UNSURE_RUN:
            break
        start += run
    while end > start:
        run = 0
        while end - 1 - run >= start and confidences[end - 1 - run] < UNSURE:
            run += 1
        if run < UNSURE_RUN:
            break
        end -= run
    return chars[start:end], confidences[start:end]


def _drop_repeats(scored, alike=0.7):
    """Drop a line that only repeats the one before it.

    A banner drawn with a shadow, or a headline on a coloured panel, can be found twice: once by
    each way of looking at the page. The two readings differ a little, so they are compared loosely
    and the one the model is less sure of goes.
    """
    kept = []
    for text, confidence, _ in scored:
        stripped = text.strip()
        if kept and stripped and SequenceMatcher(None, stripped, kept[-1][0].strip()).ratio() > alike:
            if confidence > kept[-1][1]:
                kept[-1] = (text, confidence)
            continue
        kept.append((text, confidence))
    return [text for text, _ in kept]


class PersianOCR:
    def __init__(self, weights=WEIGHTS, max_width=MAX_LINE_WIDTH, corrector=None,
                 min_confidence=MIN_CONFIDENCE, engine="own"):
        self.model = load_model(weights)
        self.max_width = max_width      # lines wider than this (after scaling) are cut in pieces
        self.corrector = corrector      # optional lexicon.Corrector for spelling correction
        self.min_confidence = min_confidence
        self.engine = engine        # "own", "vlm", or "auto" (see vlm.py)
        self.known_half_space = halfspace.load_words() if HALF_SPACE_FIX == "on" and halfspace.HALF_SPACE_FILE.exists() else None

    @torch.no_grad()
    def read_line_scored(self, line):
        """(text, confidence) of one line image. Confidence is the model's average certainty (0 to 1)
        over the characters it wrote; photos and decorations that are not text score low."""
        words, scores = [], []
        for piece in cut_long_line(line, self.max_width):
            probs = self.model(to_tensor(piece, self.max_width)[None]).softmax(-1)[0]
            chars, confidences = decode_with_confidence(probs)
            chars, confidences = _strip_unsure_ends(chars, confidences)
            scores.append(sum(confidences) / len(confidences) if confidences else 0.0)
            words.append(to_logical("".join(chars)))
        text = " ".join(words)
        if self.corrector:
            text = self.corrector.fix_text(text)
        return text, sum(scores) / len(scores)

    def _read_best(self, line, try_inverted=False):
        """Read the line; if the model is unsure, also read it with light and dark swapped
        (light text on a dark background) and keep whichever reading it trusts more."""
        text, conf = self.read_line_scored(line)
        if try_inverted and conf < SURE_CONFIDENCE:
            others = [255 - line, normalize_polarity(line)]
            for other in others:
                if other is None:
                    continue
                text2, conf2 = self.read_line_scored(other)
                if conf2 > conf:
                    text, conf = text2, conf2
        return text, conf

    def read_line(self, line):
        """Text of one line image (grayscale array)."""
        return self.read_line_scored(line)[0]

    def read_page(self, gray):
        """Text of a whole page: lines are found first, then read one by one.
        Lines with a confidence below `min_confidence` (usually parts of a photo) are left out."""
        whole_page = min(gray.shape) >= 150     # not just one line of text
        scored = []
        def prefer_split(block, parts):
            """Is a tall block better read as several lines than as one?"""
            whole = self._read_best(block, try_inverted=whole_page)[1]
            if whole >= SURE_CONFIDENCE:
                return False        # it reads fine as it is: a big headline, not two stuck lines
            scores = [self._read_best(part, try_inverted=whole_page)[1] for part in parts]
            return sum(scores) / len(scores) > whole + 0.05

        for candidates in split_line_candidates(gray, prefer_split if whole_page else None):
            text, conf = max((self._read_best(c, try_inverted=whole_page) for c in candidates),
                             key=lambda pair: pair[1])
            line = candidates[0]
            # On a whole page, a very tall piece or a 1-3 character scrap read without much
            # certainty is almost always part of a photo or a logo, not a line of text.
            if whole_page and self.known_half_space is not None:
                text = halfspace.fix_text(text, self.known_half_space)
            scrap = whole_page and conf < 0.8 and (line.shape[0] > 200 or len(text.strip()) <= 3)
            scored.append((text, conf, scrap))
        # Only filter when the page has at least one line the model reads confidently: then the
        # doubtful ones are most likely a photo or decoration. A page where nothing is read with
        # confidence (a very noisy scan, a single hard line) keeps everything it found.
        if scored and max(conf for _, conf, _ in scored) >= SURE_CONFIDENCE:
            scored = [s for s in scored if s[1] >= self.min_confidence and not s[2]]
        return "\n".join(_drop_repeats(scored))

    def _vlm_reads_it_better(self, gray):
        """Should the big vision model read this page instead of us?

        Only for a poster-like picture, only when the caller asked for it, and only if a local
        Ollama really has the model. Everything else stays with our own model.
        """
        if self.engine == "own":
            return False
        if self.engine == "vlm":
            return True
        return looks_like_a_poster(gray) and vlm.available()

    def read_file(self, path):
        """Text of an image or PDF file. Pages of a PDF are separated by a blank line."""
        pages = []
        for page in load_pages(path):
            if self._vlm_reads_it_better(page):
                ok, encoded = cv2.imencode(".png", page)
                if ok:
                    pages.append(vlm.read_image_bytes(encoded.tobytes()))
                    continue
            pages.append(self.read_page(page))
        return "\n\n".join(pages)

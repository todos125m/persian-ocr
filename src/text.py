"""Persian text helpers.

An image shows text left to right, but Persian is stored right to left. The model reads what
is on screen, so its output is in "visual" order and has to be converted back to logical order.
"""
from bidi.algorithm import get_display

from config import ZWNJ

# The bidi algorithm throws zero-width characters away, which would delete every half-space.
# A tatweel (a letter that also runs right to left) takes the half-space's place meanwhile.
_STAND_IN = "ـ"


def _reorder(text):
    return get_display(text.replace(ZWNJ, _STAND_IN)).replace(_STAND_IN, ZWNJ)


def to_visual(text):
    """Logical string -> characters in the order they appear on screen (left to right)."""
    return _reorder(text)


def to_logical(text):
    """Visual string (as read from an image) -> normal reading order."""
    return _reorder(text)

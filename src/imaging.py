"""Everything that happens to an image before the model sees it.

Reading images/PDFs, cutting a page into text lines and turning a line into a tensor.
"""
import cv2
import numpy as np
import torch

from config import (BINARIZE, DENOISE, DESKEW, LINE_HEIGHT, MAX_LINE_WIDTH, MAX_SKEW, PDF_DPI,
                    SALT_PEPPER_THRESHOLD)
from degrade import rotate

_NEIGHBOURS = np.ones((3, 3), np.float32)
_NEIGHBOURS[1, 1] = 0


def load_pages(path):
    """Yield every page of an image or PDF as a grayscale uint8 array."""
    path = str(path)
    if path.lower().endswith(".pdf"):
        try:
            import pymupdf as fitz      # current name of the package
        except ImportError:
            import fitz                 # older versions
        with fitz.open(path) as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=PDF_DPI, colorspace=fitz.csGRAY)
                yield np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    else:
        # imdecode + fromfile, because cv2.imread can't open paths with non-ASCII characters on Windows
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read image: {path}")
        yield img


def has_salt_and_pepper(gray):
    """True if the image has many isolated black pixels (no dark neighbour). Letters never look like that."""
    dark = (gray < 100).astype(np.float32)
    neighbours = cv2.filter2D(dark, -1, _NEIGHBOURS, borderType=cv2.BORDER_CONSTANT)
    return ((dark > 0) & (neighbours == 0)).mean() > SALT_PEPPER_THRESHOLD


def _binarize(gray):
    """Otsu threshold. Returns a boolean mask that is True where there is ink."""
    if DENOISE == "always" or (DENOISE == "auto" and has_salt_and_pepper(gray)):
        gray = cv2.medianBlur(gray, 3)      # single noisy pixels would otherwise count as ink
    if BINARIZE == "blackhat":      # remove the local background first: good against textured paper
        size = max(9, min(gray.shape) // 60) | 1     # odd, and bigger for bigger scans (thicker strokes)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        _, ink = cv2.threshold(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return ink > 0
    level, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if BINARIZE == "dark":          # only clearly dark pixels count as ink
        ink = (gray < level * 0.6).astype(np.uint8)
    return ink > 0


def _row_bands(ink):
    """Runs of consecutive rows that contain ink -> [[top, bottom], ...]."""
    has_ink = ink.sum(1) > max(1, 0.002 * ink.shape[1])
    bands, start = [], None
    for y, row in enumerate(has_ink):
        if row and start is None:
            start = y
        elif not row and start is not None:
            bands.append([start, y])
            start = None
    if start is not None:
        bands.append([start, len(has_ink)])
    return bands


def _merge_slivers(bands):
    """Dots and other small pieces that were split from their line are joined back to it."""
    if not bands:
        return bands
    heights = sorted(b - a for a, b in bands)
    median = heights[len(heights) // 2]
    merged = []
    for top, bottom in bands:
        is_small = (bottom - top) < 0.35 * median
        if merged and is_small and top - merged[-1][1] < 0.5 * median:
            merged[-1][1] = bottom
        else:
            merged.append([top, bottom])
    return merged


def estimate_skew(gray):
    """How many degrees the page has to be rotated to make its text lines horizontal.

    Rotates a small copy of the ink mask and keeps the angle where the rows are most unequal:
    straight text lines give some rows full of ink and others empty.
    """
    ink = _binarize(gray).astype(np.uint8)
    scale = 500 / max(ink.shape)
    if scale < 1:
        ink = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def sharpness(angle):
        h, w = ink.shape
        turned = cv2.warpAffine(ink, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h))
        return float(np.var(turned.sum(1, dtype=np.float32)))

    coarse = max(np.arange(-MAX_SKEW, MAX_SKEW + 0.01, 0.5), key=sharpness)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=sharpness))


def deskew(gray):
    """Straighten a crooked page. Single text lines (small images) are left alone."""
    if DESKEW != "on" or min(gray.shape) < 150:
        return gray
    angle = estimate_skew(gray)
    return rotate(gray, angle) if abs(angle) >= 0.3 else gray


DARK_AREA_FOR_LIGHT_TEXT = 0.10     # share of dark pixels before a page is searched for light text
LIGHT_TEXT_MIN_CONTRAST = 60    # a light-on-dark mask needs at least this much contrast to count


def _light_ink(gray):
    """Mask of light text on a dark background (posters, banners). Empty on normal dark-on-light pages."""
    size = max(9, min(gray.shape) // 60) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    level, ink = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (ink > 0) if level >= LIGHT_TEXT_MIN_CONTRAST else np.zeros(gray.shape, bool)


PHOTO_DARK_AREA = 0.07     # a page darker than this is a poster, not paper (measured, see README)


def looks_like_a_poster(gray):
    """True for a picture with text on it, false for a scanned page.

    Paper is almost all white: on our scans and on every line of the public dataset at most 6.5% of
    the pixels are dark, while the six real posters run from 8% to 73%. Nothing falls in between, so
    a single threshold tells the two apart and the caller can pick the engine that is better at each.
    """
    return min(gray.shape) >= 150 and (gray < 100).mean() > PHOTO_DARK_AREA


def _boxes(ink, shape):
    """Line rectangles (top, bottom, left, right) of one ink mask."""
    boxes = []
    for top, bottom in _merge_slivers(_row_bands(ink)):
        cols = np.where(ink[top:bottom].any(0))[0]
        if len(cols) == 0 or (bottom - top) < 6:
            continue
        pad = max(3, (bottom - top) // 5)
        boxes.append((max(0, top - pad), min(shape[0], bottom + pad),
                      max(0, cols[0] - pad), min(shape[1], cols[-1] + pad)))
    return boxes


def _drop_merged(boxes):
    """Throw away a box that swallows two or more of the others.

    A poster has dark text on light paper in one place and light text on a dark panel in another.
    Each needs its own mask, and on the wrong mask a whole panel comes back as one tall block that
    covers several real lines. That block is the one dropped here.
    """
    kept = []
    for top, bottom, left, right in boxes:
        inside = sum(top <= t and b <= bottom and not (t == top and b == bottom)
                     for t, b, _, _ in boxes)
        if inside < 2:
            kept.append((top, bottom, left, right))
    return kept


def normalize_polarity(line):
    """Turn a line into dark text on a light background all the way across.

    A poster often highlights part of a sentence by writing it in white on a coloured panel while
    the rest stays dark on light. Read as one image the model only gets one of the two halves, so
    the stretches written in light ink are inverted here and the line becomes readable in one go.
    Where a letter stands out is what tells the two apart, not the colour of the paper: light ink
    reaches further above the background than below it.
    """
    height, width = line.shape
    span = max(9, (width // 12) | 1)        # look at a stretch about one word wide
    window = np.ones(span, np.float32) / span

    def smooth(values):
        padded = np.pad(values.astype(np.float32), span // 2, mode="edge")
        return np.convolve(padded, window, mode="valid")[:width]

    background = smooth(np.median(line, axis=0))        # the text is a minority of every column
    brightest, darkest = smooth(line.max(axis=0)), smooth(line.min(axis=0))
    light_ink = (brightest - background) > (background - darkest) * 1.2
    if not light_ink.any() or light_ink.all():
        return None                                     # the whole line is already one way round
    out = line.copy()
    out[:, light_ink] = 255 - line[:, light_ink]
    return out


def _resplit(gray, box):
    """Try to break one tall box into separate lines.

    Over a photograph the gap between two text lines is not empty, so both end up in one block and
    the model reads nonsense. Looking at that block on its own gives it its own threshold, and the
    lines usually come apart. A block that is really a single big headline stays as it is.
    """
    top, bottom, left, right = box
    crop = gray[top:bottom, left:right]
    inner = _boxes(_binarize(crop), crop.shape)
    light = _boxes(_light_ink(crop), crop.shape)
    if len(light) > len(inner):
        inner = light
    if len(inner) < 2:
        return [box]
    return [(top + t, top + b, left + l, left + r) for t, b, l, r in inner]


def _overlap(a, b):
    """How much of the shorter of two boxes lies inside the other, vertically (0 to 1)."""
    shared = min(a[1], b[1]) - max(a[0], b[0])
    return shared / max(1, min(a[1] - a[0], b[1] - b[0]))


def _group_boxes(boxes):
    """Boxes of the same text line (found by both masks) end up in one group."""
    groups = []
    for box in sorted(boxes):
        for group in groups:
            if _overlap(group[0], box) > 0.6:
                group.append(box)
                break
        else:
            groups.append([box])
    return groups


def split_line_candidates(gray, prefer_split=None):
    """Text lines of a page, each as a list of possible crops (usually one).

    A poster has dark text on light paper in one place and light text on a dark panel in another,
    so both are looked for. Where the two ways of looking disagree about the same line, both crops
    are returned and the caller (ocr.PersianOCR) keeps whichever the model reads with more certainty.
    """
    gray = deskew(gray)
    boxes = _boxes(_binarize(gray), gray.shape)
    # Light text only exists where there is a dark area to put it on. A normal scan is almost all
    # paper, and looking for light text there would only invent lines, so it is skipped.
    if min(gray.shape) >= 150 and (gray < 100).mean() > DARK_AREA_FOR_LIGHT_TEXT:
        light = _boxes(_light_ink(gray), gray.shape)
        if light:
            boxes = _drop_merged(sorted(boxes + light))
    # A block much taller than a normal line may be two lines stuck together over a photo. It is
    # only taken apart if the caller says the pieces read better than the block, so a big headline
    # (which the pieces would ruin) is left alone.
    if boxes and prefer_split is not None and min(gray.shape) >= 150:
        heights = sorted(bottom - top for top, bottom, _, _ in boxes)
        tall = 2 * heights[len(heights) // 2]
        taken_apart = []
        for box in boxes:
            parts = _resplit(gray, box) if box[1] - box[0] > tall else [box]
            if len(parts) > 1 and prefer_split(gray[box[0]:box[1], box[2]:box[3]],
                                               [gray[t:b, l:r] for t, b, l, r in parts]):
                taken_apart += parts
            else:
                taken_apart.append(box)
        boxes = taken_apart
    return [[gray[top:bottom, left:right] for top, bottom, left, right in group]
            for group in _group_boxes(boxes)]


def split_lines(gray):
    """Cut a page into text lines, top to bottom. Returns one grayscale crop per line."""
    return [group[0] for group in split_line_candidates(gray)]


def cut_long_line(line, max_width=MAX_LINE_WIDTH):
    """Split a line that is too wide for the model into pieces, right to left.

    Cuts are made at the emptiest column near each cut point so words are not split.
    """
    h, w = line.shape
    if w * LINE_HEIGHT / h <= max_width:
        return [line]
    ink_per_col = _binarize(line).sum(0)
    chunk = int(max_width * h / LINE_HEIGHT * 0.9)
    pieces, right = [], w
    while right > 0:
        left = max(0, right - chunk)
        if left > 0:
            window = ink_per_col[left: left + chunk // 4 + 1]
            left += int(np.argmin(window))
        pieces.append(line[:, left:right])
        right = left
    return pieces


def to_tensor(gray, max_width=MAX_LINE_WIDTH):
    """Grayscale line (dark text on light background) -> tensor of shape (1, LINE_HEIGHT, W)."""
    h, w = gray.shape
    new_w = max(8, min(max_width, int(round(w * LINE_HEIGHT / h))))
    interpolation = cv2.INTER_AREA if h > LINE_HEIGHT else cv2.INTER_LINEAR
    a = cv2.resize(gray, (new_w, LINE_HEIGHT), interpolation=interpolation).astype(np.float32) / 255.0
    return torch.from_numpy((a - 0.5) / 0.5)[None]

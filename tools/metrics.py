"""Error rates and small helpers shared by evaluate.py and the bench_* scripts.

Pure python on purpose: the bench scripts run in other virtual environments that do not have torch.
"""
import _src  # noqa: F401  (adds ../src to the import path)

# Arabic letters/digits that other OCR engines like to output -> the Persian ones we compare with
_ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک",
    **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)},
})
_INVISIBLE = "‎‏﻿"  # direction marks and BOM


def normalize(text):
    for ch in _INVISIBLE:
        text = text.replace(ch, "")
    return text.translate(_ARABIC_TO_PERSIAN).strip()


def edit_distance(a, b):
    """Levenshtein distance. Works on strings (characters) or lists (words)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer_wer(pairs):
    """pairs: [(predicted, truth), ...] -> (character error rate, word error rate)."""
    chars = char_errors = words = word_errors = 0
    for pred, truth in pairs:
        char_errors += edit_distance(pred, truth)
        chars += len(truth)
        word_errors += edit_distance(pred.split(), truth.split())
        words += len(truth.split())
    return char_errors / max(chars, 1), word_errors / max(words, 1)


def closest(target, candidates):
    """The candidate line most similar to target ('' if there are none)."""
    return min(candidates, key=lambda c: edit_distance(c, target)) if candidates else ""


def lines_from_boxes(boxes, gap=25):
    """Group detector boxes into text lines.

    boxes: [(y_center, right_edge, text), ...]. Boxes whose y differs by less than `gap` pixels
    belong to one line; inside a line they are read from the right edge to the left.
    """
    lines, current, last_y = [], [], None
    for y, right, text in sorted(boxes, key=lambda b: (b[0], -b[1])):
        if last_y is not None and y - last_y > gap:
            lines.append(current)
            current = []
        current.append((right, text))
        last_y = y
    if current:
        lines.append(current)
    return [" ".join(t for _, t in sorted(line, key=lambda b: -b[0])) for line in lines]


def report(truth_lines, pred_lines, name="", align="position"):
    """Print truth/prediction line by line and the overall CER / WER.

    align="position": line i of the output is compared with line i of the truth.
    align="closest":  every truth line is compared with the most similar output line. This is
                      kinder to engines that skip or merge lines, which would otherwise shift
                      every following line.
    """
    pred_lines = [normalize(p) for p in pred_lines]
    pairs = []
    print(f"lines: truth={len(truth_lines)} pred={len(pred_lines)}  (align: {align})\n")
    for i, truth in enumerate(truth_lines):
        if align == "closest":
            pred = closest(truth, pred_lines)
        else:
            pred = pred_lines[i] if i < len(pred_lines) else ""
        pairs.append((pred, truth))
        print(f"truth: {truth}\npred : {pred}\n")
    cer, wer = cer_wer(pairs)
    label = f"{name} " if name else ""
    print(f"{label}CER = {cer:.1%}   WER = {wer:.1%}")
    return cer, wer

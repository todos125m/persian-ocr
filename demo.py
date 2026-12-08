"""Persian OCR from the command line.

    python demo.py                          asks for the input and output paths
    python demo.py scan.pdf                 writes scan.txt next to the input
    python demo.py scan.png out.txt         writes out.txt
    python demo.py some_folder [out_folder] reads every image/PDF in the folder
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))     # the program code lives in src/
import argparse
import os

from config import SUPPORTED_EXTS
from lexicon import VOCAB_FILE, Corrector, load_vocab
from ocr import PersianOCR


def clean_path(s):
    """Drag-and-drop and copy-paste add quotes and invisible direction marks; remove them."""
    for ch in ("﻿", "‎", "‏"):
        s = s.replace(ch, "")
    return s.strip().strip('"').strip("'").strip()


def is_valid_path(p):
    """False if the path has characters Windows doesn't allow (the colon of a drive letter is fine)."""
    rest = p[2:] if len(p) > 1 and p[1] == ":" else p
    return not any(c in '<>:"|?*' for c in rest)


def process_folder(ocr, folder, out_folder):
    os.makedirs(out_folder, exist_ok=True)
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(SUPPORTED_EXTS))
    for name in files:
        text = ocr.read_file(os.path.join(folder, name))
        out_path = os.path.join(out_folder, os.path.splitext(name)[0] + ".txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[{name}]\n{text}\n")
    print(f"{len(files)} file(s) processed. Output saved in: {out_folder}")


def process_file(ocr, path, out_path):
    text = ocr.read_file(path)
    if os.path.isdir(out_path):     # an output folder was given: use the input's name inside it
        out_path = os.path.join(out_path, os.path.splitext(os.path.basename(path))[0] + ".txt")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nSaved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Persian OCR for images and scanned PDFs.")
    parser.add_argument("input", nargs="?", help="image, PDF or folder (asked interactively if missing)")
    parser.add_argument("output", nargs="?", help=".txt file, or output folder when the input is a folder")
    parser.add_argument("--spell", action="store_true",
                        help="fix misspelled words with the word list vocab.txt (helps on news-like text, "
                             "can change rare correct words on other text; off by default)")
    parser.add_argument("--engine", choices=["auto", "own", "vlm"], default="auto",
                        help="auto (default): our model; a poster-like picture goes to a local "
                             "vision-language model only if Ollama is running with one, otherwise "
                             "our model too. own: our model, always, never touches the network. "
                             "vlm: the big model for everything (needs Ollama). See src/vlm.py.")
    args = parser.parse_args()

    interactive = args.input is None
    path = clean_path(input("Enter the path of an image / PDF file or a folder: ") if interactive else args.input)
    if not os.path.exists(path):
        raise SystemExit(f"File or folder not found: {path}")

    is_folder = os.path.isdir(path)
    default_out = os.path.join(path, "ocr_output") if is_folder else os.path.splitext(path)[0] + ".txt"
    if args.output:
        out = clean_path(args.output)
    elif interactive:
        kind = "folder" if is_folder else ".txt file"
        out = clean_path(input(f"Where to save the text ({kind})? Press Enter for default [{default_out}]: ")) or default_out
    else:
        out = default_out
    if not is_valid_path(out):
        print(f"Invalid output path: {out!r}\nUsing the default instead: {default_out}")
        out = default_out

    corrector = None
    if args.spell:
        if not VOCAB_FILE.exists():
            raise SystemExit(f"Word list not found: {VOCAB_FILE}\nCreate it with: python tools/build_vocab.py IDPL-PFOD.zip")
        corrector = Corrector(load_vocab(), min_count=3)
    ocr = PersianOCR(corrector=corrector, engine=args.engine)
    try:
        if is_folder:
            process_folder(ocr, path, out)
        else:
            process_file(ocr, path, out)
    except ValueError as e:     # unreadable image
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()

"""Settings shared by training and recognition. Most things you may want to tweak are here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the project folder (src/ lives inside it)
WEIGHTS = ROOT / "model" / "ocr_fa.pt"
WORDS_FILE = ROOT / "tools" / "words.txt"

# --- input handling -------------------------------------------------------
LINE_HEIGHT = 32        # every text line is scaled to this height before it goes to the model
MAX_LINE_WIDTH = 1400   # wider lines are cut into pieces first (see imaging.cut_long_line)
PDF_DPI = 200           # resolution used when a PDF page is turned into an image
# Salt-and-pepper noise (random black dots) makes the line finder think the whole image is text.
# "auto": a median filter is used for finding the lines, but only on images that have such noise
# (it slightly hurts clean images). "always" / "none" switch it on / off. OCR_DENOISE overrides it.
DENOISE = os.environ.get("OCR_DENOISE", "auto")
# How ink is told from background when finding lines. "blackhat" removes the local background first
# (much better on textured paper, same on clean images); "otsu" is the plain global threshold.
BINARIZE = os.environ.get("OCR_BINARIZE", "blackhat")
DESKEW = os.environ.get("OCR_DESKEW", "on")     # straighten crooked pages before finding the lines
MAX_SKEW = 6.0          # degrees; a page more crooked than this is not straightened
# Lines the model is less sure of than this (0 to 1) are dropped from the output; 0 keeps every line.
MIN_CONFIDENCE = float(os.environ.get("OCR_MIN_CONF", "0.7"))
HALF_SPACE_FIX = os.environ.get("OCR_HALFSPACE_FIX", "on")   # "off": keep the half-spaces exactly as the model wrote them
SURE_CONFIDENCE = 0.85      # ...but only on a page where at least one line is read with this much certainty
SALT_PEPPER_THRESHOLD = 0.005   # share of isolated black pixels; the dataset's noisy images have ~0.019, clean ones < 0.002
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
SUPPORTED_EXTS = IMAGE_EXTS + (".pdf",)

# --- alphabet -------------------------------------------------------------
# The model can only output these characters. Changing this list changes the size of the
# output layer, so the model has to be trained again.
LETTERS = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآئءةأ"
DIGITS = "۰۱۲۳۴۵۶۷۸۹"
PUNCTUATION = "،.؟:-()/!؛"
ZWNJ = "‌"     # half-space ("می‌کنم"). Added last, so the ids of all other characters did not change
ALPHABET = LETTERS + DIGITS + PUNCTUATION + " " + ZWNJ

# --- synthetic training data ---------------------------------------------
# Fonts are looked up in FONT_DIRS, in order. Set OCR_FONT_DIR to use another folder (e.g. on Linux).
# The second folder is where Windows puts fonts a user installed only for themselves.
FONT_DIRS = [Path(os.environ["OCR_FONT_DIR"])] if os.environ.get("OCR_FONT_DIR") else [
    ROOT / "fonts",                      # free Persian faces shipped with the project, if present
    Path(r"C:\Windows\Fonts"),
    Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
]
FONT_DIR = FONT_DIRS[0]     # kept for code that only wants the main folder
# A font that does not have the Persian letters is skipped automatically (see synth.usable_fonts).
FONT_FILES = ["tahoma.ttf", "tahomabd.ttf", "arial.ttf", "arialbd.ttf", "times.ttf",
              "timesbd.ttf", "segoeui.ttf", "segoeuib.ttf", "verdana.ttf", "calibri.ttf",
              "calibrib.ttf", "seguisb.ttf", "segoeuil.ttf",
              # Persian / Arabic faces: much closer to the fonts of real books and posters
              "Vazirmatn-Black.ttf", "Vazirmatn-Bold.ttf", "Vazirmatn-Regular.ttf", "A Hemmat.ttf",
              "DUBAI-BOLD.TTF", "DUBAI-MEDIUM.TTF", "DUBAI-REGULAR.TTF",
              "majalla.ttf", "majallab.ttf", "simpo.ttf", "simpbdo.ttf", "trado.ttf", "tradbdo.ttf",
              "andlso.ttf", "arabtype.ttf", "aldhabi.ttf",
              # Open-source Persian faces (fonts/ folder). These are what real books and posters
              # are set in, so they matter more than the Windows ones for Persian print.
              "Estedad-Black.ttf", "Estedad-ExtraBold.ttf", "Estedad-Bold.ttf", "Estedad-SemiBold.ttf",
              "Estedad-Medium.ttf", "Estedad-Regular.ttf",
              "Sahel-Black.ttf", "Sahel-Bold.ttf", "Sahel.ttf",
              "Samim-Bold.ttf", "Samim.ttf",
              "Shabnam-Bold.ttf", "Shabnam-Medium.ttf", "Shabnam.ttf", "Shabnam-Light.ttf",
              "Vazirmatn-ExtraBold.ttf", "Vazirmatn-SemiBold.ttf"]
FONT_SIZES = [10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 64]
MAX_TEXT_LEN = 30       # characters per generated training line

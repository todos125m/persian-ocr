"""Pick the file and the place for the text in normal Windows dialogs, no paths to type.

    double-click start.bat        or        python gui.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))     # the program code lives in src/
import os
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

from config import SUPPORTED_EXTS
from ocr import PersianOCR

FILE_TYPES = [("Images and PDF", " ".join("*" + ext for ext in SUPPORTED_EXTS)), ("All files", "*.*")]


def ask_input():
    return filedialog.askopenfilename(title="Choose a scanned image or PDF", filetypes=FILE_TYPES)


def ask_output(input_path):
    return filedialog.asksaveasfilename(
        title="Where should the text be saved?", defaultextension=".txt",
        initialdir=os.path.dirname(input_path),
        initialfile=os.path.splitext(os.path.basename(input_path))[0] + ".txt",
        filetypes=[("Text file", "*.txt")])


def show_text(root, text, out_path):
    """Window with the recognised text. Returns True if the user wants to read another file."""
    win = tk.Toplevel(root)
    win.title("Recognised text")
    win.geometry("720x520")
    tk.Label(win, text=f"Saved to: {out_path}", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
    box = scrolledtext.ScrolledText(win, font=("Tahoma", 12), wrap="word")
    box.tag_configure("rtl", justify="right")
    # Tk lays text out left to right, which sends the final "." to the wrong side. An invisible
    # right-to-left mark at the start of each line makes the whole line right to left.
    RLM = "‏"
    shown = "\n".join(RLM + line + RLM for line in text.split("\n"))
    box.insert("1.0", shown, "rtl")
    box.configure(state="disabled")
    box.pack(fill="both", expand=True, padx=8, pady=8)

    again = {"value": False}

    def read_another():
        again["value"] = True
        win.destroy()

    buttons = tk.Frame(win)
    buttons.pack(pady=(0, 8))
    tk.Button(buttons, text="Open the .txt file", command=lambda: os.startfile(out_path)).pack(side="left", padx=4)
    tk.Button(buttons, text="Read another file", command=read_another).pack(side="left", padx=4)
    tk.Button(buttons, text="Close", command=win.destroy).pack(side="left", padx=4)
    win.lift()
    win.wait_window()
    return again["value"]


def main():
    root = tk.Tk()
    root.withdraw()
    ocr = None
    while True:
        path = ask_input()
        if not path:
            break
        out_path = ask_output(path)
        if not out_path:
            break
        if ocr is None:
            # Loading the model takes a moment, so only once and only when needed. "auto" means a
            # poster-like picture goes to the big vision model when one happens to be installed
            # (see src/vlm.py); with nothing installed this is exactly our own model.
            ocr = PersianOCR(engine="auto")
        try:
            text = ocr.read_file(path)
        except Exception as e:      # unreadable image, broken PDF, ...
            messagebox.showerror("Cannot read this file", str(e))
            continue
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        if not show_text(root, text, out_path):
            break
    root.destroy()


if __name__ == "__main__":
    main()

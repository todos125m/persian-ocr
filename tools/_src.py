"""Imported first by every script in tools/: makes the program code in ../src importable."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

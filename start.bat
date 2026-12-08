@echo off
rem Double-click to start: choose a scanned image / PDF, then choose where to save the text.
cd /d "%~dp0"
python gui.py || (
    echo.
    echo Could not start. Is Python installed, and did you run:  pip install -r requirements.txt
    pause
)

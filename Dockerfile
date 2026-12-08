FROM python:3.12-slim
WORKDIR /app
# CPU-only torch (~200 MB). Separate layer so it stays cached if a later step fails.
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 numpy opencv-python-headless pillow pymupdf arabic-reshaper python-bidi
COPY src/ ./src/
COPY model/ ./model/
COPY demo.py ./
ENTRYPOINT ["python", "demo.py"]
# build:  docker build -t ocr-fa .
# run (one file):   docker run --rm -v "%cd%":/data ocr-fa /data/sample_scan.pdf /data/out.txt
# run (asks paths): docker run --rm -it -v "%cd%":/data ocr-fa      (then type /data/yourfile.pdf)

"""Optional second engine: a local vision-language model served by Ollama.

Our own model is small, fast and the best of the two on scanned pages and PDFs. On a poster, where
coloured text sits on a photograph, a large vision-language model reads far better (measured on six
real posters: 5.3% character error against our 14.8%). Running one needs several gigabytes and a
graphics card, so it is never required: if Ollama is not there, or the model is not pulled, this
module reports itself unavailable and `ocr.PersianOCR` quietly uses our own model for everything.

    python demo.py poster.jpg --engine auto    # our model, or the big one for poster-like images
    python demo.py poster.jpg --engine vlm     # always the big one (fails if it is not installed)
    python demo.py scan.pdf   --engine own     # our model only, never the network (the default)
"""
import base64
import json
import os
import urllib.error
import urllib.request

def _base_url():
    """Where Ollama answers. Honours OLLAMA_HOST the way Ollama itself writes it.

    Ollama's own setting is often just "0.0.0.0:11434" or "127.0.0.1:11434" with no scheme, so a
    missing "http://" is added; 0.0.0.0 is a listen-on-all address, not somewhere to connect to,
    so it is read as the local machine. Inside Docker, point this at the host instead:
    -e OLLAMA_HOST=http://host.docker.internal:11434
    """
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip() or "127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    return host.replace("://0.0.0.0", "://127.0.0.1").rstrip("/")


HOST = _base_url()
MODEL = os.environ.get("OCR_VLM_MODEL", "qwen2.5vl:7b")
PROMPT = ("متن فارسی داخل این تصویر را دقیقاً بخوان و فقط خود متن را خط به خط بنویس. "
          "هیچ توضیح، ترجمه یا حرف اضافه ننویس.")


def available(timeout=2.0):
    """True if a local Ollama is running and has the model. Never raises."""
    try:
        with urllib.request.urlopen(f"{HOST}/api/tags", timeout=timeout) as r:
            names = [m.get("name", "") for m in json.load(r).get("models", [])]
        return any(n == MODEL or n.startswith(MODEL.split(":")[0] + ":") for n in names)
    except Exception:
        return False


def read_image_bytes(data, timeout=600):
    """Text of one image (png/jpeg bytes) as the vision model reads it."""
    body = json.dumps({
        "model": MODEL,
        "prompt": PROMPT,
        "images": [base64.b64encode(data).decode()],
        "stream": False,
        "options": {"temperature": 0},        # no guessing: we want the same answer every time
    }).encode()
    request = urllib.request.Request(f"{HOST}/api/generate", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.load(r)["response"].strip()

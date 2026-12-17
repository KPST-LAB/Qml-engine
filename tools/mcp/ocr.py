# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/ocr.py — MCP server "ocr": text of an image or a scanned PDF. From qml-router's
# qml_ocr.py: PaddleOCR with lang="korean" (Korean, English and digits in one engine); tesseract
# (kor+eng) when PaddleOCR is not installed. A PDF is read with pdftotext first; pages without a
# text layer are rendered (pdftoppm, 150 dpi, at most 10 pages) and recognized; without poppler-utils
# PyMuPDF does both.
# qml_serve calls it for read_attachment (images, scanned PDFs); the bytes come base64-encoded.
# Device: PaddleOCR uses the GPU when one is visible (paddlepaddle-gpu; limit its memory with FLAGS_gpu_memory_limit_mb
# in the server's env of --mcp-config); QML_OCR_DEVICE=cpu hides the GPU. On the CPU it runs without
# oneDNN (paddle 3.3's oneDNN path stops on PP-OCRv5; that was qml-router's CPU failure too).

import base64
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

if os.environ.get("QML_OCR_DEVICE", "").lower() == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

MAX_BYTES = 32 << 20
MAX_PAGES = 10
_paddle = None


def paddle():
    """
    out: the PaddleOCR engine (loaded once), None when not installed
    """
    global _paddle
    if _paddle is None:
        try:
            import paddle as pd
            from paddleocr import PaddleOCR
            kw = {}
            if not (pd.device.is_compiled_with_cuda() and pd.device.cuda.device_count() > 0):
                # on the CPU without oneDNN: paddle 3.3's oneDNN path stops on PP-OCRv5 ("ConvertPirAttribute2Runtime
                # Attribute not support", 4090 host with CPU paddle, 2026-10-09; qml-router's CPU run failed too)
                kw["enable_mkldnn"] = False
            # the page's longer side is taken down to 1,920 pixels for the text detector: its memory and time then do not
            # grow with the page (a 2,600 x 3,700 page took 13 GB of GPU memory and failed under a 6 GB limit; at 1,920
            # the same page reads all its lines in 0.4 s with 4.2 GB, H200 2026-11-18)
            _paddle = PaddleOCR(lang="korean", use_doc_orientation_classify=False, use_doc_unwarping=False,
                                use_textline_orientation=False, text_det_limit_side_len=1920, text_det_limit_type="max", **kw)
        except Exception:
            _paddle = False
    return _paddle or None


def image_text(path):
    """
    in:  path — image file
    out: recognized lines
    """
    eng = paddle()
    if eng is not None:
        texts = []
        for page in eng.predict(path) or []:
            texts.extend(page.get("rec_texts", []) if hasattr(page, "get") else [])
        return "\n".join(t for t in texts if t).strip()
    if shutil.which("tesseract"):
        r = subprocess.run(["tesseract", path, "-", "-l", "kor+eng"], capture_output=True, timeout=120)
        if r.returncode != 0:
            r = subprocess.run(["tesseract", path, "-", "-l", "eng"], capture_output=True, timeout=120)
        return r.stdout.decode("utf-8", "replace").strip()
    raise ToolError("no OCR engine installed (paddleocr or tesseract)")


def pdf_text(path, d):
    """
    in:  path — PDF; d — work directory
    out: the text layer, pages without one recognized as images (poppler tools, else PyMuPDF)
    """
    if not shutil.which("pdftotext"):
        try:
            import pymupdf as fitz
        except ImportError:
            try:
                import fitz  # PyMuPDF before 1.24
            except ImportError:
                raise ToolError("no PDF reader (poppler-utils or PyMuPDF)")
        out = []
        doc = fitz.open(path)
        for i, page in enumerate(doc):
            if i >= MAX_PAGES:
                break
            t = page.get_text().strip()
            if len(t) < 20:
                img = os.path.join(d, f"p{i + 1}.png")
                page.get_pixmap(dpi=150).save(img)
                t = image_text(img)
            if t:
                out.append(f"[page {i + 1}]\n{t}")
        return "\n\n".join(out)
    out = []
    n_pages = MAX_PAGES
    if shutil.which("pdfinfo"):
        r = subprocess.run(["pdfinfo", path], capture_output=True, timeout=30)
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            if line.startswith("Pages:"):
                n_pages = min(MAX_PAGES, int(line.split()[1]))
    for p in range(1, n_pages + 1):
        t = ""
        if shutil.which("pdftotext"):
            r = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), path, "-"], capture_output=True, timeout=60)
            t = r.stdout.decode("utf-8", "replace").strip()
        if len(t) < 20 and shutil.which("pdftoppm"):
            base = os.path.join(d, f"p{p}")
            subprocess.run(["pdftoppm", "-r", "150", "-png", "-f", str(p), "-l", str(p), "-singlefile", path, base],
                           capture_output=True, timeout=120)
            if os.path.exists(base + ".png"):
                t = image_text(base + ".png")
        if t:
            out.append(f"[page {p}]\n{t}")
    return "\n\n".join(out)


def read(args):
    """
    in:  args — {"data": base64 bytes, "name"?, "mime"?}
    out: the document's text
    """
    try:
        raw = base64.b64decode(str(args.get("data") or ""), validate=True)
    except Exception:
        raise ToolError("data: base64 bytes required")
    if not raw:
        raise ToolError("data: empty")
    if len(raw) > MAX_BYTES:
        raise ToolError(f"larger than {MAX_BYTES >> 20} MiB")
    mime = str(args.get("mime") or "").lower()
    is_pdf = raw[:5] == b"%PDF-" or mime == "application/pdf"
    ext = ".pdf" if is_pdf else ".png" if raw[:4] == b"\x89PNG" else ".jpg" if raw[:3] == b"\xff\xd8\xff" else \
        ".webp" if raw[8:12] == b"WEBP" else ".tif" if raw[:4] in (b"II*\x00", b"MM\x00*") else ".bmp" if raw[:2] == b"BM" else \
        "." + mime.split("/")[-1] if mime.startswith("image/") else ".png"
    with tempfile.TemporaryDirectory(prefix="qml-ocr-") as d:
        path = os.path.join(d, "in" + ext)
        with open(path, "wb") as f:
            f.write(raw)
        text = pdf_text(path, d) if is_pdf else image_text(path)
    return text or "(no text recognized)"


TOOLS = [({"name": "read",
           "description": "Text of an image (OCR) or a PDF (text layer, scanned pages by OCR).",
           "inputSchema": {"type": "object", "properties": {
               "data": {"type": "string", "description": "file bytes, base64"},
               "name": {"type": "string"}, "mime": {"type": "string"}},
               "required": ["data"], "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": False, "idempotentHint": True}}, read)]

if __name__ == "__main__":
    serve("qml-ocr", "1.0", TOOLS)

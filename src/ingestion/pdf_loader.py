import hashlib
import fitz  # PyMuPDF
import pymupdf4llm
import re

def clean_md(text):
    text = re.sub(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", "", text, flags=re.DOTALL)
    text = text.replace("<br>", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def looks_garbled(text):
    words = text.split()
    if len(words) < 20:
        return False
    return sum(1 for w in words if len(w) <= 2) / len(words) > 0.5


def load_pdf(path):
    """One dict per page: Markdown text (tables kept as Markdown)."""
    doc = fitz.open(path)
    md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True)
    pages, skipped = [], 0
    for i, p in enumerate(md_pages, start=1):
        text = p["text"]
        if not text.strip() or looks_garbled(text):
            skipped += 1   # OCR fallback goes here in Phase 7
            continue
        pages.append({"text": text, "page": i, "source": path.name})
    print(f"{path.name}: kept {len(pages)} pages, skipped {skipped}")
    return pages
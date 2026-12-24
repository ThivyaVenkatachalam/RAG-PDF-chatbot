import hashlib
import re
import fitz  # PyMuPDF
import pymupdf4llm


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_md(text):
    text = re.sub(
        r"<!-- Start of picture text -->.*?<!-- End of picture text -->",
        "", text, flags=re.DOTALL,
    )
    text = text.replace("<br>", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def looks_garbled(text):
    words = text.split()
    if len(words) < 20:
        return False
    return sum(1 for w in words if len(w) <= 2) / len(words) > 0.5

def ocr_page(doc, page_no):
    """OCR one page. Returns '' if pytesseract/Tesseract isn't available."""
    try:
        import pytesseract
        from PIL import Image
        # Windows: uncomment and fix the path if Tesseract isn't on PATH
        # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        pix = doc[page_no - 1].get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img)
    except Exception:
        return ""

def load_pdf(path):
    doc = fitz.open(path)
    md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True)
    pages, skipped, ocred = [], 0, 0
    for i, p in enumerate(md_pages, start=1):
        text = clean_md(p["text"])
        if len(text) < 30:                      # likely a scanned/image page
            text = ocr_page(doc, i).strip()
            if text:
                ocred += 1
        if not text or looks_garbled(text):
            skipped += 1
            continue
        pages.append({"text": text, "page": i, "source": path.name})
    print(f"{path.name}: kept {len(pages)} pages (OCR {ocred}), skipped {skipped}")
    return pages
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)
_HEADING = re.compile(r"^(#{1,4})\s+(.*)$", re.MULTILINE)


def _sections(text):
    """Yield (heading, body) pairs split at Markdown headings."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        yield "", text
        return
    if matches[0].start() > 0:
        yield "", text[: matches[0].start()]
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield m.group(2).strip(), text[m.end():end]


def chunk_pages(pages, file_hash=""):
    chunks = []
    for p in pages:
        n = 0
        for heading, body in _sections(p["text"]):
            if not body.strip():
                continue
            for piece in _splitter.split_text(body):
                text = f"{heading}\n{piece}" if heading else piece
                chunks.append({
                    "id": f"{file_hash[:12]}-p{p['page']}-c{n}",
                    "text": text,
                    "source": p["source"],
                    "page": p["page"],
                    "section": heading,
                    "file_hash": file_hash,
                })
                n += 1
    return chunks
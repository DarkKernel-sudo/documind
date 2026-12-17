import fitz  # PyMuPDF
from ..config import CHUNK_WORDS, CHUNK_OVERLAP


def extract_pages(data: bytes) -> list[str]:
    """Return the text of each page (index 0 = page 1)."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        return [page.get_text("text").strip() for page in doc]


def chunk_pages(pages: list[str]) -> list[dict]:
    """Split each page into overlapping word windows, keeping the page number."""
    chunks = []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for page_no, text in enumerate(pages, start=1):
        words = text.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            chunks.append({"text": piece, "page": page_no})
            if start + CHUNK_WORDS >= len(words):
                break
    for i, c in enumerate(chunks):
        c["index"] = i
    return chunks

import re
import time
import chromadb
from google import genai
from google.genai import types, errors
from ..config import GEMINI_API_KEY, EMBED_MODEL, CHROMA_PATH

client = genai.Client(api_key=GEMINI_API_KEY)
_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = _chroma.get_or_create_collection("documind", metadata={"hnsw:space": "cosine"})

TPM_LIMIT = 25000      # stay under the free-tier 30k/min
BATCH_TOKENS = 12000   # max estimated tokens per request
_window: list[tuple[float, int]] = []


def _est_tokens(text: str) -> int:
    return len(text) // 3 + 1


def _wait_for_budget(tokens: int) -> None:
    while True:
        now = time.time()
        _window[:] = [(t, n) for t, n in _window if now - t < 60]
        used = sum(n for _, n in _window)
        if not _window or used + tokens <= TPM_LIMIT:
            _window.append((now, tokens))
            return
        time.sleep(max(1.0, 60 - (now - _window[0][0]) + 0.5))


def _embed_batch(batch: list[str], task: str):
    for attempt in range(6):
        try:
            return client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task),
            )
        except errors.APIError as e:
            if e.code != 429 or attempt == 5:
                raise
            m = re.search(r"retry in (\d+)", str(e))
            time.sleep(int(m.group(1)) + 2 if m else 30)


def _embed(texts: list[str], task: str) -> list[list[float]]:
    vectors, batch, batch_tokens = [], [], 0
    def flush():
        nonlocal batch, batch_tokens
        if batch:
            _wait_for_budget(batch_tokens)
            res = _embed_batch(batch, task)
            vectors.extend(e.values for e in res.embeddings)
            batch, batch_tokens = [], 0
    for t in texts:
        n = _est_tokens(t)
        if batch and (batch_tokens + n > BATCH_TOKENS or len(batch) >= 100):
            flush()
        batch.append(t)
        batch_tokens += n
    flush()
    return vectors

def index_chunks(document_id: int, chunks: list[dict]) -> None:
    vectors = _embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    collection.add(
        ids=[f"{document_id}-{c['index']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[
            {"document_id": document_id, "page": c["page"], "chunk_index": c["index"]}
            for c in chunks
        ],
    )


def search(document_id: int, question: str, k: int) -> list[dict]:
    """Retrieve top-k chunks, filtered to a single document."""
    qvec = _embed([question], "RETRIEVAL_QUERY")[0]
    res = collection.query(
        query_embeddings=[qvec],
        n_results=k,
        where={"document_id": document_id},
    )
    return [
        {"text": t, "page": m["page"]}
        for t, m in zip(res["documents"][0], res["metadatas"][0])
    ]


def delete_document(document_id: int) -> None:
    collection.delete(where={"document_id": document_id})

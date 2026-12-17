import json
import re
import time
from google.genai import types, errors
from .embeddings import client
from ..config import GEN_MODEL
QA_SYSTEM = (
    "You answer questions about a document using ONLY the provided context excerpts. "
    "Cite the page for each claim like (p. 3). If the answer is not in the context, say "
    "you could not find it in the document. Do not use outside knowledge."
)


def _generate(contents, system: str | None = None, json_mode: bool = False) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json" if json_mode else "text/plain",
        temperature=0.2,
    )
    for attempt in range(5):
        try:
            res = client.models.generate_content(model=GEN_MODEL, contents=contents, config=config)
            return res.text or ""
        except errors.APIError as e:
            if e.code not in (429, 500, 503, 504) or attempt == 4:
                raise
            m = re.search(r"retry in (\d+)", str(e))
            time.sleep(int(m.group(1)) + 1 if m else 2 ** (attempt + 1))


def answer(question: str, chunks: list[dict], history: list[dict]) -> str:
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
    prompt = (
        f"Context excerpts:\n{context}\n\n"
        f"Conversation so far:\n{convo or '(none)'}\n\n"
        f"Question: {question}"
    )
    return _generate(prompt, system=QA_SYSTEM)


def _split(text: str, size: int = 12000) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


def summarize(text: str) -> str:
    """Map-reduce: summarize sections, then merge the section summaries."""
    parts = _split(text)
    if len(parts) == 1:
        return _generate(
            f"Write a clear summary of this document with a short overview and key points:\n\n{text}"
        )
    partials = [
        _generate(f"Summarize this section of a longer document in detail:\n\n{p}")
        for p in parts
    ]
    merged = "\n\n".join(partials)
    return _generate(
        "Combine these section summaries into one coherent summary with a short "
        f"overview and key points:\n\n{merged}"
    )


def extract(text: str) -> dict:
    prompt = (
        "Extract important information from this document. Return JSON with keys: "
        '"title", "document_type", "people" (list), "organizations" (list), '
        '"dates" (list), "amounts" (list of {"label","value"}), "key_terms" (list), '
        '"action_items" (list). Use empty lists when nothing is found.\n\n'
        f"{text[:60000]}"
    )
    raw = _generate(prompt, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw}

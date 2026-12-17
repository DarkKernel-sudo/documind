from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import config
from .models import init_db, get_db, Document, Conversation, Message
from .services import pdf, embeddings, llm

from fastapi import Request
from fastapi.responses import JSONResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="DocuMind", lifespan=lifespan)

@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


class AskBody(BaseModel):
    question: str
    conversation_id: int | None = None


def doc_or_404(db: Session, doc_id: int) -> Document:
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@app.post("/documents")
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_MB} MB)")
    try:
        pages = pdf.extract_pages(data)
    except Exception:
        raise HTTPException(400, "Could not read this PDF")
    chunks = pdf.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No text found. This looks like a scanned PDF; OCR is needed.")

    doc = Document(
        filename=file.filename, pages=len(pages), chunk_count=len(chunks),
        text="\n\n".join(f"[Page {i}]\n{t}" for i, t in enumerate(pages, 1) if t),
    )
    db.add(doc)
    db.commit()
    try:
        embeddings.index_chunks(doc.id, chunks)
    except Exception as e:
        db.delete(doc)
        db.commit()
        raise HTTPException(502, f"Embedding failed: {e}")
    return {"id": doc.id, "filename": doc.filename, "pages": doc.pages, "chunks": doc.chunk_count}


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.id.desc()).all()
    return [
        {"id": d.id, "filename": d.filename, "pages": d.pages, "created_at": d.created_at}
        for d in docs
    ]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = doc_or_404(db, doc_id)
    embeddings.delete_document(doc.id)
    db.delete(doc)
    db.commit()
    return {"deleted": doc_id}


@app.post("/documents/{doc_id}/ask")
def ask(doc_id: int, body: AskBody, db: Session = Depends(get_db)):
    doc_or_404(db, doc_id)
    if body.conversation_id:
        convo = db.get(Conversation, body.conversation_id)
        if not convo or convo.document_id != doc_id:
            raise HTTPException(404, "Conversation not found for this document")
    else:
        convo = Conversation(document_id=doc_id)
        db.add(convo)
        db.commit()

    history = [{"role": m.role, "content": m.content} for m in convo.messages[-6:]]
    chunks = embeddings.search(doc_id, body.question, config.TOP_K)
    reply = llm.answer(body.question, chunks, history)
    sources = sorted({c["page"] for c in chunks})

    db.add(Message(conversation_id=convo.id, role="user", content=body.question))
    db.add(Message(conversation_id=convo.id, role="assistant", content=reply, sources=sources))
    db.commit()
    return {"conversation_id": convo.id, "answer": reply, "pages": sources}


@app.post("/documents/{doc_id}/summary")
def summary(doc_id: int, db: Session = Depends(get_db)):
    doc = doc_or_404(db, doc_id)
    return {"summary": llm.summarize(doc.text)}


@app.post("/documents/{doc_id}/extract")
def extract(doc_id: int, db: Session = Depends(get_db)):
    doc = doc_or_404(db, doc_id)
    return llm.extract(doc.text)


@app.get("/documents/{doc_id}/conversations")
def list_conversations(doc_id: int, db: Session = Depends(get_db)):
    convos = db.query(Conversation).filter_by(document_id=doc_id).order_by(Conversation.id.desc()).all()
    return [{"id": c.id, "created_at": c.created_at} for c in convos]


@app.get("/conversations/{conv_id}")
def get_conversation(conv_id: int, db: Session = Depends(get_db)):
    convo = db.get(Conversation, conv_id)
    if not convo:
        raise HTTPException(404, "Conversation not found")
    return {
        "id": convo.id,
        "document_id": convo.document_id,
        "messages": [
            {"role": m.role, "content": m.content, "pages": m.sources, "created_at": m.created_at}
            for m in convo.messages
        ],
    }


app.mount("/static", StaticFiles(directory=config.BASE_DIR / "frontend"), name="static")


@app.get("/")
def home():
    return FileResponse(config.BASE_DIR / "frontend" / "index.html")

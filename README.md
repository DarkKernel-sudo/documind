# DocuMind: AI Document Assistant

Upload a PDF, then ask questions about it, get summaries, and extract key information. Every answer cites the pages it came from, and conversations are saved.

Built with **Python, FastAPI, Google Gemini and ChromaDB** using retrieval-augmented generation (RAG).

## Features

- **Upload PDFs** (text-based, up to 20 MB by default)
- **Ask questions** and get answers grounded in the document, with page citations
- **Conversation history** saved per document, with follow-up questions that understand context
- **Summaries** of short or long documents (long files are summarized in stages)
- **Information extraction**: people, organizations, dates, amounts, key terms and action items
- **Delete documents** along with their vectors and chats
- Clean single-page web UI with markdown-formatted answers

## How it works

```
PDF -> extract text per page -> split into overlapping chunks (with page numbers)
    -> embed chunks with Gemini -> store in ChromaDB

Question -> embed -> retrieve top matching chunks (filtered by document)
         -> Gemini answers using only those chunks -> answer + page citations
```

Chat history and document records live in SQLite. Vectors live in ChromaDB. Retrieval is always filtered by document ID, so answers never mix files.

## Tech stack

| Part | Tool |
|---|---|
| API | FastAPI + Uvicorn |
| LLM | Google Gemini (via `google-genai`) |
| Embeddings | Gemini embedding model |
| Vector database | ChromaDB (local, persistent) |
| App database | SQLite + SQLAlchemy |
| PDF parsing | PyMuPDF |
| Frontend | Vanilla HTML/CSS/JS (marked + DOMPurify) |

## Project structure

```
documind/
  app/
    main.py            # FastAPI app and routes
    config.py          # settings from .env
    models.py          # SQLAlchemy tables
    services/
      pdf.py           # text extraction and chunking
      embeddings.py    # Gemini embeddings, rate-limit handling, ChromaDB
      llm.py           # Q&A, summary and extraction prompts, retries
  frontend/
    index.html         # web UI
  samples/
    Nova_Cafe_Business_Plan.pdf   # test document
  requirements.txt
  .env.example
```

## Getting started

**Requirements:** Python 3.12 or 3.13 (3.14+ may fail to install dependencies) and a free [Gemini API key](https://aistudio.google.com).

```bash
git clone https://github.com/YOUR_USERNAME/documind.git
cd documind
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and add your key:

```
GEMINI_API_KEY=your_key_here
```

Start the server:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the app, or http://127.0.0.1:8000/docs for the interactive API docs.

To try it quickly, upload `samples/Nova_Cafe_Business_Plan.pdf` and ask "When is Nova Cafe planned to open?"

## Configuration

Set these in `.env`:

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | none | Your Gemini API key (required) |
| `GEN_MODEL` | see `config.py` | Model for answers, summaries and extraction |
| `EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `MAX_UPLOAD_MB` | `20` | Maximum PDF size |

Google changes available model names from time to time. If you get a 404 "model not found" error, update `GEN_MODEL` to a current model from AI Studio.

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/documents` | Upload and index a PDF |
| GET | `/documents` | List documents |
| DELETE | `/documents/{id}` | Delete a document, its vectors and chats |
| POST | `/documents/{id}/ask` | Ask a question `{question, conversation_id?}` |
| POST | `/documents/{id}/summary` | Generate a summary |
| POST | `/documents/{id}/extract` | Extract structured information |
| GET | `/documents/{id}/conversations` | List chats for a document |
| GET | `/conversations/{id}` | Load a chat's messages |

## Troubleshooting

- **`429 RESOURCE_EXHAUSTED`**: you hit the free-tier rate limit. The app waits and retries automatically, but large PDFs upload slowly on the free tier. Enabling billing removes the limit.
- **`503 UNAVAILABLE`**: Google's model is busy. The app retries automatically.
- **`404 model not found`**: change `GEN_MODEL` in `.env`.
- **"No text found" on upload**: the PDF is scanned images. OCR is not supported yet.
- **`DLL load failed` on Windows**: install the Microsoft Visual C++ Redistributable, or pin an older PyMuPDF.
- **`numpy` build errors during install**: you are on a Python version that is too new. Use 3.12 or 3.13.

## Roadmap

- [ ] OCR for scanned PDFs
- [ ] Streaming answers
- [ ] User accounts
- [ ] Multi-document questions
- [ ] Docker setup

## Author

Built by Muhammad Hadi.

## License

MIT, see [LICENSE](LICENSE).
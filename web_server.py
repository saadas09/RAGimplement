from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_engine import RAGEngine
from groq_env import get_groq_model


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
UPLOADS_DIR = BASE_DIR / "uploads"

app = FastAPI(title="RAG System")

rag: RAGEngine | None = None

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB per file
MAX_TOTAL_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB combined


class AskRequest(BaseModel):
    question: str


@app.on_event("startup")
def _startup() -> None:
    global rag
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    rag = RAGEngine()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.post("/api/ask")
async def ask(req: AskRequest):
    if rag is None:
        raise HTTPException(status_code=503, detail="Server not ready")

    try:
        result = rag.ask(req.question)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}") from e

    return {
        "answer": result.answer,
        "context": result.context,
        "sources": result.sources,
    }


@app.post("/api/upload")
async def upload(file: list[UploadFile] = File(...)):
    if rag is None:
        raise HTTPException(status_code=503, detail="Server not ready")
    if not file:
        raise HTTPException(status_code=400, detail="No files were uploaded")

    documents: list[tuple[str, str]] = []
    total_bytes = 0

    for upload in file:
        filename = (upload.filename or "document").strip() or "document"
        data = await upload.read()

        if not data:
            raise HTTPException(status_code=400, detail=f"Uploaded file is empty: {filename}")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large ({filename}). Max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )

        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Total upload too large (max {MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB)",
            )

        # Save for reference/debugging
        safe_name = filename.replace("/", "_").replace("\\", "_")
        saved_path = UPLOADS_DIR / safe_name
        try:
            saved_path.write_bytes(data)
        except Exception:
            # Not fatal; ingestion can still proceed
            pass

        try:
            text = rag.extract_text_from_bytes(
                filename=filename,
                content_type=upload.content_type,
                data=data,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read '{filename}': {e}") from e

        documents.append((filename, text))

    try:
        rag.ingest_documents(documents=documents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest documents: {e}") from e

    return {
        "ok": True,
        "documentName": rag.active_document_name,
        "documentNames": rag.active_document_names,
    }


@app.get("/api/health")
def health():
    return {
        "ok": rag is not None,
        "model": get_groq_model(),
        "documentName": getattr(rag, "active_document_name", None),
        "documentNames": getattr(rag, "active_document_names", None),
        "hasDocument": bool(rag.has_document()) if rag is not None else False,
    }

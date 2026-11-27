"""FastAPI application: pages, streaming summarization, history, exports and analytics."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import db, exporters
from app.config import BASE_DIR, MAX_UPLOAD_MB
from app.pipeline import Job, process
from app.text_utils import LANGUAGES

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("multilingua")

FORMATS = {"paragraph", "bullets", "notes"}
ENGINES = {"auto", "abstractive", "extractive"}
EXPORT_TYPES = {
    "txt": ("text/plain; charset=utf-8", "txt"),
    "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
    "pdf": ("application/pdf", "pdf"),
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="MultiLingua AI Summarizer PRO", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/languages")
def languages():
    return LANGUAGES


def _frame(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse(job: Job):
    try:
        for event in process(job):
            yield _frame(event)
    except ValueError as exc:  # user-facing problems
        yield _frame({"type": "error", "message": str(exc)})
    except Exception:
        log.exception("Summarization failed")
        yield _frame({"type": "error", "message": "Something went wrong. Check the server log."})


@app.post("/api/summarize/stream")
async def summarize_stream(
    text: str = Form(""),
    file: Optional[UploadFile] = File(None),
    target_lang: str = Form(""),
    output_format: str = Form("paragraph"),
    ratio: float = Form(0.3),
    engine: str = Form("auto"),
):
    if output_format not in FORMATS:
        raise HTTPException(400, "output_format must be paragraph, bullets or notes")
    if engine not in ENGINES:
        raise HTTPException(400, "engine must be auto, abstractive or extractive")
    if not 0.05 <= ratio <= 1.0:
        raise HTTPException(400, "ratio must be between 0.05 and 1.0")
    if target_lang and target_lang not in LANGUAGES:
        raise HTTPException(400, "Unsupported output language")

    file_bytes, filename = None, None
    if file is not None and file.filename:
        limit = MAX_UPLOAD_MB * 1024 * 1024
        file_bytes = await file.read(limit + 1)
        if len(file_bytes) > limit:
            raise HTTPException(413, f"File is too large (max {MAX_UPLOAD_MB} MB)")
        filename = file.filename
    if not text.strip() and file_bytes is None:
        raise HTTPException(400, "Provide text or upload a file.")

    job = Job(text=text, filename=filename, file_bytes=file_bytes, target_lang=target_lang,
              output_format=output_format, ratio=ratio, engine=engine)
    return StreamingResponse(
        _sse(job),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/history")
def history(limit: int = 20):
    return db.history(max(1, min(limit, 100)))


@app.get("/api/analytics")
def analytics():
    return db.analytics()


@app.get("/api/summaries/{sid}/export")
def export(sid: int, fmt: str = "pdf"):
    if fmt not in EXPORT_TYPES:
        raise HTTPException(400, "fmt must be txt, docx or pdf")
    row = db.get_summary(sid)
    if row is None:
        raise HTTPException(404, "Summary not found")

    title = f"MultiLingua summary #{sid} ({row['detected_lang']})"
    try:
        if fmt == "txt":
            data = exporters.to_txt(title, row["summary"])
        elif fmt == "docx":
            data = exporters.to_docx(title, row["summary"])
        else:
            data = exporters.to_pdf(title, row["summary"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    media, ext = EXPORT_TYPES[fmt]
    return Response(
        data,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="summary-{sid}.{ext}"'},
    )
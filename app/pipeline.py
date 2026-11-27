"""Orchestrates the whole pipeline and yields progress events for live UI updates."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from app import db, models
from app.chunking import Chunk, deduplicate, semantic_chunks
from app.config import MAX_INPUT_CHARS
from app.extraction import extract
from app.text_utils import (LANGUAGES, detect_language, join_sentences,
                            preprocess, split_sentences, top_keywords)

log = logging.getLogger(__name__)
REDUCE_LIMIT = 400  # combined section summaries above this are condensed again


@dataclass
class Job:
    text: str = ""
    filename: str | None = None
    file_bytes: bytes | None = None
    target_lang: str = ""              # "" keeps the source language
    output_format: str = "paragraph"   # paragraph | bullets | notes
    ratio: float = 0.3
    engine: str = "auto"               # auto | abstractive | extractive


def _progress(stage: str, pct: int, message: str) -> dict:
    return {"type": "progress", "stage": stage, "progress": pct, "message": message}


def _extractive(chunk: Chunk, ratio: float) -> str:
    """Keep the most central sentences of one chunk (centroid similarity)."""
    k = min(len(chunk.sentences), max(1, round(len(chunk.sentences) * ratio)))
    centrality = chunk.vecs @ chunk.vecs.mean(axis=0)
    keep = sorted(np.argsort(-centrality)[:k].tolist())
    return join_sentences([chunk.sentences[i] for i in keep], chunk.script)


def _reduce(parts: list[str], target_tokens: int, depth: int = 0) -> str:
    """Map-reduce: condense groups of section summaries until they fit the model window."""
    text = " ".join(parts)
    if len(parts) == 1 or models.count_tokens(text) <= REDUCE_LIMIT or depth >= 3:
        return text

    groups: list[list[str]] = []
    cur: list[str] = []
    for p in parts:
        if cur and models.count_tokens(" ".join(cur + [p])) > REDUCE_LIMIT:
            groups.append(cur)
            cur = []
        cur.append(p)
    groups.append(cur)

    merged = [
        models.abstractive_summary(" ".join(g), max_new_tokens=max(40, target_tokens // len(groups)))
        if len(g) > 1 else g[0]
        for g in groups
    ]
    return _reduce(merged, target_tokens, depth + 1)


def format_summary(text: str, fmt: str, keywords: list[str]) -> str:
    sentences = split_sentences(text) or [text]
    if fmt == "bullets":
        return "\n".join(f"• {s}" for s in sentences)
    if fmt == "notes":
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
        kw = ", ".join(keywords) or "none"
        return f"Key notes\n{numbered}\n\nKeywords: {kw}"
    return text


def process(job: Job) -> Iterator[dict]:
    started = time.time()
    warnings: list[str] = []

    yield _progress("extract", 5, "Reading input")
    if job.file_bytes is not None:
        raw, source_type = extract(job.filename or "", job.file_bytes)
    else:
        raw, source_type = job.text, "text"
    if len(raw) > MAX_INPUT_CHARS:
        raise ValueError(f"Input is too long (max {MAX_INPUT_CHARS:,} characters).")

    yield _progress("preprocess", 12, "Cleaning and normalising text")
    text = preprocess(raw)
    if not text:
        raise ValueError("No readable text was found in the input.")

    yield _progress("language", 18, "Detecting language")
    lang = detect_language(text)
    src = lang["code"].split("-")[0]
    final_lang = job.target_lang or src

    yield _progress("model", 22, "Loading AI engine (the first run can take a minute)")
    engine = job.engine
    if engine == "auto":
        engine = "abstractive" if models.ml_ready() else "extractive"
    elif engine == "abstractive" and not models.ml_ready():
        raise ValueError("The AI model is unavailable. Install requirements-ml.txt or choose the fast engine.")

    sentences = split_sentences(text)
    original_tokens = models.count_tokens(text)

    yield _progress("embed", 30, f"Computing semantic embeddings for {len(sentences)} sentences")
    vecs = models.embed(sentences)

    yield _progress("optimize", 40, "Removing duplicate and boilerplate sentences")
    kept, kept_vecs, removed = deduplicate(sentences, vecs)
    if not kept:
        raise ValueError("The text has no meaningful sentences to summarize.")
    tokens_saved = max(0, original_tokens - sum(models.count_tokens(s) for s in kept))

    yield _progress("chunk", 50, "Building semantic chunks")
    chunks = semantic_chunks(kept, kept_vecs, script=lang["script"])
    total_tokens = sum(c.tokens for c in chunks)
    target_tokens = max(40, min(700, round(total_tokens * job.ratio)))
    per_chunk = max(30, min(180, target_tokens // len(chunks)))

    parts: list[str] = []
    for i, chunk in enumerate(chunks):
        pct = 55 + int(30 * i / len(chunks))
        yield _progress("summarize", pct, f"Summarising section {i + 1} of {len(chunks)}")
        if engine == "abstractive":
            parts.append(models.abstractive_summary(chunk.text, max_new_tokens=per_chunk))
        else:
            parts.append(_extractive(chunk, job.ratio))

    parts = [p for p in parts if p.strip()]
    if not parts:
        raise ValueError("The model produced no summary. Try different text or the fast engine.")
    summary = _reduce(parts, target_tokens) if engine == "abstractive" \
        else join_sentences(parts, lang["script"])

    # Translate only the final summary (not the whole document), which keeps cost low.
    if final_lang != src:
        yield _progress("translate", 90, f"Translating summary to {LANGUAGES.get(final_lang, final_lang)}")
        try:
            summary = models.translate(summary, src, final_lang)
        except Exception as exc:
            log.warning("Translation failed: %s", exc)
            warnings.append("Translation model unavailable, so the summary is in the source language.")
            final_lang = src

    yield _progress("format", 94, "Formatting output")
    summary = format_summary(summary, job.output_format, top_keywords(text))

    input_words, summary_words = len(text.split()), len(summary.split())
    seconds = round(time.time() - started, 2)
    row_id = db.save_summary(
        created_at=time.time(), source_type=source_type, filename=job.filename,
        detected_lang=src, target_lang=final_lang, output_format=job.output_format,
        input_words=input_words, summary_words=summary_words, chunks=len(chunks),
        tokens_saved=tokens_saved, seconds=seconds, summary=summary,
    )
    yield {
        "type": "result",
        "id": row_id,
        "summary": summary,
        "detected_lang": src,
        "detected_script": lang["script"],
        "confidence": lang["confidence"],
        "target_lang": final_lang,
        "engine": engine,
        "chunks": len(chunks),
        "duplicates_removed": removed,
        "tokens_saved": tokens_saved,
        "compression": round(100 * (1 - summary_words / input_words), 1) if input_words else 0.0,
        "seconds": seconds,
        "warnings": warnings,
    }
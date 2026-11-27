"""Lazily loaded ML models. Every entry point has a fallback so the app works without them."""
from __future__ import annotations

import logging
import zlib

import numpy as np

from app.config import EMBED_MODEL, ENABLE_ML, SUMMARY_MODEL
from app.text_utils import split_sentences, tokenize

log = logging.getLogger(__name__)
_cache: dict = {}


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Embeddings (semantic similarity) ----------

def _embedder():
    if "embedder" not in _cache:
        model = None
        if ENABLE_ML:
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(EMBED_MODEL)
            except Exception as exc:
                log.warning("Embedding model unavailable, using hashed fallback: %s", exc)
        _cache["embedder"] = model
    return _cache["embedder"]


def embed(sentences: list[str]) -> np.ndarray:
    """Unit-length vectors, one per sentence."""
    model = _embedder()
    if model is not None:
        vecs = model.encode(sentences, normalize_embeddings=True,
                            batch_size=32, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    # Fallback: deterministic hashed bag-of-words (crc32 is stable across runs).
    dim = 2048
    mat = np.zeros((len(sentences), dim), dtype=np.float32)
    for i, sent in enumerate(sentences):
        for tok in tokenize(sent):
            mat[i, zlib.crc32(tok.encode("utf-8")) % dim] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


# ---------- Abstractive summarizer (mT5) ----------

def _seq2seq():
    if "seq2seq" not in _cache:
        if not ENABLE_ML:
            raise RuntimeError("ML models are disabled (ENABLE_ML=0)")
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SUMMARY_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARY_MODEL).to(_device()).eval()
        _cache["seq2seq"] = (tok, model)
    return _cache["seq2seq"]


def ml_ready() -> bool:
    if "ml_ready" not in _cache:
        try:
            _seq2seq()
            _cache["ml_ready"] = True
        except Exception as exc:
            log.warning("Abstractive model unavailable: %s", exc)
            _cache["ml_ready"] = False
    return _cache["ml_ready"]


def count_tokens(text: str) -> int:
    """Real model token count once the tokenizer is loaded, otherwise an estimate."""
    if "seq2seq" in _cache:
        tok, _ = _cache["seq2seq"]
        return len(tok.encode(text, add_special_tokens=False))
    return max(1, int(len(text.split()) * 1.4))


def abstractive_summary(text: str, max_new_tokens: int = 128) -> str:
    import torch
    tok, model = _seq2seq()
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max(8, max_new_tokens // 3),
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tok.decode(out[0], skip_special_tokens=True).strip()


# ---------- Translation (applied to the final summary only) ----------

_MT_CACHE: dict = {}


def _translate_pair(text: str, src: str, tgt: str) -> str:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    if name not in _MT_CACHE:
        _MT_CACHE[name] = (MarianTokenizer.from_pretrained(name),
                           MarianMTModel.from_pretrained(name).eval())
    tok, model = _MT_CACHE[name]

    sentences = split_sentences(text) or [text]
    enc = tok(sentences, return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**enc, num_beams=4, max_new_tokens=256)
    sep = "" if tgt == "zh" else " "
    return sep.join(tok.batch_decode(out, skip_special_tokens=True))


def translate(text: str, src: str, tgt: str) -> str:
    """Translate directly when English is involved, otherwise pivot through English."""
    if src == tgt:
        return text
    hops = [(src, tgt)] if "en" in (src, tgt) else [(src, "en"), ("en", tgt)]
    for a, b in hops:
        text = _translate_pair(text, a, b)
    return text
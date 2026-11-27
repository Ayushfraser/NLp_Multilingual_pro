"""Token optimization (duplicate/boilerplate removal) and semantic chunking."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app import models
from app.text_utils import join_sentences, tokenize


@dataclass
class Chunk:
    index: int
    sentences: list[str]
    vecs: np.ndarray
    tokens: int
    script: str = "Latin"

    @property
    def text(self) -> str:
        return join_sentences(self.sentences, self.script)


def deduplicate(sentences: list[str], vecs: np.ndarray,
                threshold: float = 0.92, min_content_tokens: int = 2):
    """Drop boilerplate (too few content words) and near-duplicate sentences.
    Returns (kept_sentences, kept_vecs, removed_count)."""
    kept_idx: list[int] = []
    kept_mat = np.zeros_like(vecs)
    removed = 0
    for i, sent in enumerate(sentences):
        if len(tokenize(sent)) < min_content_tokens:
            removed += 1
            continue
        k = len(kept_idx)
        if k and float((kept_mat[:k] @ vecs[i]).max()) >= threshold:
            removed += 1
            continue
        kept_mat[k] = vecs[i]
        kept_idx.append(i)
    return ([sentences[i] for i in kept_idx],
            kept_mat[: len(kept_idx)].copy(),
            removed)


def semantic_chunks(sentences: list[str], vecs: np.ndarray, script: str = "Latin",
                    max_tokens: int = 400, min_tokens: int = 80,
                    percentile: float = 20.0) -> list[Chunk]:
    """Start a new chunk at topic shifts (low similarity between neighbouring
    sentences) once the chunk is big enough, and never exceed max_tokens."""
    n = len(sentences)
    if n == 0:
        return []
    counts = [models.count_tokens(s) for s in sentences]

    if n > 1:
        sims = (vecs[:-1] * vecs[1:]).sum(axis=1)  # cosine, since vectors are unit length
        threshold = float(np.percentile(sims, percentile))
    else:
        sims, threshold = np.array([]), -1.0

    groups: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i in range(n):
        topic_shift = i > 0 and sims[i - 1] < threshold
        over_budget = cur_tokens + counts[i] > max_tokens
        if cur and (over_budget or (topic_shift and cur_tokens >= min_tokens)):
            groups.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += counts[i]
    groups.append(cur)

    return [
        Chunk(index=k,
              sentences=[sentences[i] for i in g],
              vecs=vecs[g],
              tokens=sum(counts[i] for i in g),
              script=script)
        for k, g in enumerate(groups)
    ]
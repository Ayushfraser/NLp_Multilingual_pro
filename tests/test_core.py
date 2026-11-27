import numpy as np

from app import db, models
from app.chunking import deduplicate, semantic_chunks
from app.pipeline import Job, process
from app.text_utils import detect_script, preprocess, split_sentences


def test_preprocess_repairs_hyphenation_and_drops_page_numbers():
    raw = "This is docu-\nment text here.\n\n1\n\nSecond paragraph."
    assert preprocess(raw) == "This is document text here.\n\nSecond paragraph."


def test_decimals_and_devanagari_sentences_split_correctly():
    assert split_sentences("Pi is 3.14 roughly. Done now.")[0] == "Pi is 3.14 roughly."
    assert len(split_sentences("यह पहला वाक्य है। यह दूसरा वाक्य है।")) == 2
    assert detect_script("नमस्ते दुनिया यह एक परीक्षण है") == "Devanagari"


def test_deduplicate_removes_exact_duplicates():
    sents = [
        "Solar panels convert sunlight into electricity.",
        "Solar panels convert sunlight into electricity.",
        "Wind turbines generate power from moving air.",
    ]
    kept, kept_vecs, removed = deduplicate(sents, models.embed(sents))
    assert removed == 1
    assert len(kept) == len(kept_vecs) == 2


def test_semantic_chunks_respect_token_budget():
    sents = [f"Sentence number {i} discusses topic {i % 3} in detail." for i in range(30)]
    chunks = semantic_chunks(sents, models.embed(sents), max_tokens=40, min_tokens=10)
    assert sum(len(c.sentences) for c in chunks) == 30
    assert all(c.tokens <= 40 for c in chunks)


def test_end_to_end_extractive_bullets():
    db.init_db()
    text = (
        "Renewable energy adoption is accelerating across the world. "
        "Solar and wind power now supply a growing share of electricity. "
        "Governments are offering incentives to speed up the transition. "
        "The weather forecast for tomorrow predicts light rain in the city. "
        "Battery storage is making renewable power more reliable at night. "
        "Analysts expect investment in clean energy to keep rising."
    )
    events = list(process(Job(text=text, ratio=0.3, engine="extractive", output_format="bullets")))
    result = next(e for e in events if e["type"] == "result")
    assert result["engine"] == "extractive"
    assert result["summary"].startswith("• ")
    assert result["id"] > 0
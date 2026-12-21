"""Local TF-IDF Retrieval-Augmented Generation (RAG) Engine for AquaTwin.

Automatically indexes all JSON category files inside data/knowledge_base/
(with fallback to data/knowledge_base.json) using TF-IDF + cosine similarity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "knowledge_base"
KB_FALLBACK_FILE = ROOT / "data" / "knowledge_base.json"

_rag_cache: Dict[str, Any] = {}


def _load_all_docs() -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    if KB_DIR.exists():
        for json_file in sorted(KB_DIR.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as file:
                data = json.load(file)
                if isinstance(data, list):
                    docs.extend(data)
    if not docs and KB_FALLBACK_FILE.exists():
        with open(KB_FALLBACK_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            if isinstance(data, list):
                docs.extend(data)
    return docs


def _load_index():
    """Load all knowledge-base files and build the TF-IDF vector index once."""
    if "docs" in _rag_cache:
        return _rag_cache["docs"], _rag_cache["vectorizer"], _rag_cache["matrix"]

    docs = _load_all_docs()
    if not docs:
        return [], None, None

    corpus = [
        f"{d.get('topic', '')} {d.get('title', '')} {d.get('content', '')}"
        for d in docs
    ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        lowercase=True,
    )
    matrix = vectorizer.fit_transform(corpus)

    _rag_cache["docs"] = docs
    _rag_cache["vectorizer"] = vectorizer
    _rag_cache["matrix"] = matrix
    return docs, vectorizer, matrix


def get_kb_stats() -> Dict[str, Any]:
    """Return document count and topic breakdown."""
    docs, _, _ = _load_index()
    topics: Dict[str, int] = {}
    for d in docs:
        t = d.get("topic", "General")
        topics[t] = topics.get(t, 0) + 1
    return {"total_documents": len(docs), "topics": topics}


def retrieve(query: str, top_k: int = 2, min_score: float = 0.08) -> List[Dict[str, Any]]:
    """Return the top_k most relevant knowledge-base entries with similarity scores."""
    docs, vectorizer, matrix = _load_index()
    if not docs or vectorizer is None or matrix is None:
        return []

    clean_query = (query or "").strip().replace("₃", "3").replace("₅", "5")
    if not clean_query:
        return []

    query_vec = vectorizer.transform([clean_query])
    scores = cosine_similarity(query_vec, matrix).flatten()

    ranked_indices = scores.argsort()[::-1]
    results: List[Dict[str, Any]] = []

    for idx in ranked_indices[:top_k]:
        score = float(scores[idx])
        if score < min_score:
            continue
        doc = docs[int(idx)]
        results.append({
            "id": doc.get("id"),
            "topic": doc.get("topic"),
            "title": doc.get("title"),
            "source": doc.get("source"),
            "content": doc.get("content"),
            "score": round(score, 3),
        })

    return results

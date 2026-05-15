"""Stage 7: Bi-encoder semantic scoring.

Uses a sentence-transformer (all-MiniLM-L6-v2) when available.
Falls back gracefully to TF-IDF-style keyword scoring if the model
cannot be loaded (no network, test environment, cold start).

The model is injected via set_encoder() so tests can substitute a mock
without patching internals.
"""

from __future__ import annotations
import re
import numpy as np
from app.catalogue.loader import CatalogueItem
from app.pipeline.state_reconstruction import ConversationState

MODEL_NAME = "all-MiniLM-L6-v2"
_PRIORITY_KEYS = {"Knowledge & Skills", "Ability & Aptitude", "Personality & Behavior"}

# Module-level encoder — None means "not yet attempted"
_encoder: object | None | bool = None  # False = failed to load


def set_encoder(enc: object | None) -> None:
    """Inject a custom encoder (or None to force keyword fallback). Used in tests."""
    global _encoder
    _encoder = enc if enc is not None else False


def _get_encoder() -> object | None:
    global _encoder
    if _encoder is False:
        return None
    if _encoder is not None:
        return _encoder
    try:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(MODEL_NAME)
    except Exception:
        _encoder = False
    return _encoder if _encoder is not False else None


# ── Embedding path ────────────────────────────────────────────────────────────

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _embed_scores(query: str, items: list[CatalogueItem]) -> list[float]:
    enc = _get_encoder()
    if enc is None:
        return _keyword_scores(query, items)
    corpus = [f"{i.name}. {i.description}" for i in items]
    vecs = enc.encode([query] + corpus, normalize_embeddings=True)
    q_vec = vecs[0]
    return [_cosine(q_vec, v) for v in vecs[1:]]


# ── Keyword fallback ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _keyword_scores(query: str, items: list[CatalogueItem]) -> list[float]:
    q_tokens = _tokenize(query)
    scores = []
    for item in items:
        corpus_tokens = _tokenize(f"{item.name} {item.description}")
        overlap = len(q_tokens & corpus_tokens)
        scores.append(overlap / (len(q_tokens) + 1))
    return scores


# ── Main entry point ──────────────────────────────────────────────────────────

def _build_query(state: ConversationState) -> str:
    return " ".join(p for p in [state.role, state.seniority] if p) or "professional assessment"


def score_and_filter(
    items: list[CatalogueItem],
    state: ConversationState,
) -> list[CatalogueItem]:
    if not items:
        return []

    query = _build_query(state)
    base_scores = _embed_scores(query, items)

    scored: list[tuple[CatalogueItem, float]] = []
    for item, sim in zip(items, base_scores):
        # Hard filter: duration cap
        if state.duration_max and item.duration:
            try:
                mins = int("".join(filter(str.isdigit, item.duration)))
                if mins > state.duration_max:
                    continue
            except ValueError:
                pass

        # Hard filter: language
        user_langs = state.languages or ["English (USA)"]
        if item.languages and not any(l in user_langs for l in item.languages):
            continue

        # Soft boost: priority key categories
        key_boost = len(_PRIORITY_KEYS & set(item.keys)) * 0.05
        scored.append((item, sim + key_boost))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [item for item, _ in scored]
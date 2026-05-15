"""Smoke tests — no external deps required beyond pytest + httpx."""

import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


# ── Shared mock encoder ───────────────────────────────────────────────────────

class _FakeEncoder:
    """Returns deterministic random vectors so scoring runs without HuggingFace."""
    def encode(self, texts: list[str], normalize_embeddings: bool = False) -> np.ndarray:
        rng = np.random.default_rng(seed=42)
        vecs = rng.random((len(texts), 32)).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / (norms + 1e-9)
        return vecs


@pytest.fixture(autouse=True)
def inject_fake_encoder():
    """Inject a fake encoder for all tests to avoid HuggingFace network calls."""
    import app.pipeline.scoring as scoring
    scoring.set_encoder(_FakeEncoder())
    yield
    scoring.set_encoder(None)  # reset (will become False = skip real load too)
    scoring._encoder = None    # fully reset so next suite can re-init


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health():
    r = client.get("/health")
    assert r.status_code == 200


def test_clarify_when_no_seniority():
    r = client.post("/chat", json={"messages": [
        {"role": "user", "content": "I need to hire a Java developer"}
    ]})
    assert r.status_code == 200
    body = r.json()
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is False
    assert "?" in body["reply"]


def test_turn_budget_exceeded():
    messages = []
    for _ in range(4):
        messages.append({"role": "user", "content": "hire mid Java developer"})
        messages.append({"role": "assistant", "content": "ok"})
    r = client.post("/chat", json={"messages": messages})
    assert r.status_code == 400


def test_full_conversation_returns_recommendations(tmp_path, monkeypatch):
    """With a minimal catalogue and mocked LLM reply, full state returns recommendations."""
    catalogue = [
        {
            "entity_id": "001",
            "name": "Java 8 (New)",
            "link": "https://www.shl.com/java8",
            "job_levels": ["Mid-Professional"],
            "job_levels_raw": "Mid-Professional,",
            "languages": ["English (USA)"],
            "languages_raw": "English (USA),",
            "duration": "30 minutes",
            "duration_raw": "",
            "status": "ok",
            "remote": "yes",
            "adaptive": "yes",
            "description": "Tests Java developer skills.",
            "keys": ["Knowledge & Skills"],
        }
    ]
    cat_file = tmp_path / "catalogue.json"
    cat_file.write_text(json.dumps(catalogue))

    import app.catalogue.loader as loader
    monkeypatch.setattr(loader, "CATALOGUE_PATH", cat_file)
    loader.load.cache_clear()

    # Mock the single LLM call (stage 10 reply generation)
    mock_msg = MagicMock()
    mock_msg.content = [MagicMock(text="Here are your assessments for a mid-level Java developer.")]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_msg

    with patch("app.pipeline.orchestrator._client", mock_client):
        r = client.post("/chat", json={"messages": [
            {"role": "user", "content": "Hiring a mid-level Java developer"},
            {"role": "assistant", "content": "What seniority?"},
            {"role": "user", "content": "Mid-level, around 4 years"},
        ]})

    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["recommendations"], list)
    assert body["reply"]
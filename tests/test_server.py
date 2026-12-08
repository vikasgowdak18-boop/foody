"""Phase 7 server & end-to-end UI integration tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from src.rag.generator import GroqAnswerGenerator
from src.rag.pipeline import ReviewIntelPipeline
from src.rag.resolver import RestaurantResolver
from src.rag.retriever import ReviewRetriever
from src.server import create_app, parse_answer_sections

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "data" / "processed" / "restaurant_index.json"
CHROMA_DIR = ROOT / "data" / "Chroma"


class _FakeCompletions:
    def create(self, **kwargs):  # noqa: ANN003, ANN201
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "### Summary\n"
                            "Customers reported rude staff and cold masala dosa [Review 1][Review 3].\n\n"
                            "### Positive Feedback\n"
                            "- No positive points mentioned in the retrieved reviews.\n\n"
                            "### Negative Feedback & Common Complaints\n"
                            "- Arrogant staff behaviour [Review 2].\n"
                            "- Cold masala dosa [Review 3].\n\n"
                            "### Suggested Improvements\n"
                            "- Improve staff hospitality training and food temperature checks."
                        )
                    )
                )
            ]
        )


class _FakeGroqClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_parse_answer_sections() -> None:
    raw = (
        "### Summary\nShort summary.\n\n"
        "### Positive Feedback\n- Good dosas\n\n"
        "### Negative Feedback & Common Complaints\n- Slow service\n\n"
        "### Suggested Improvements\n- Speed up kitchen"
    )
    parsed = parse_answer_sections(raw)
    assert parsed["summary"] == "Short summary."
    assert parsed["positive"] == ["Good dosas"]
    assert parsed["negative"] == ["Slow service"]
    assert parsed["improvements"] == ["Speed up kitchen"]


def test_server_end_to_end_routes() -> None:
    if not INDEX_PATH.exists() or not CHROMA_DIR.exists():
        pytest.skip("Processed index or ChromaDB not present locally.")

    pipeline = ReviewIntelPipeline(
        resolver=RestaurantResolver(INDEX_PATH),
        retriever=ReviewRetriever(CHROMA_DIR),
        generator=GroqAnswerGenerator(api_key="gsk_server_test"),
    )
    app = create_app(pipeline=pipeline, client_override=_FakeGroqClient())
    client = TestClient(app)

    # 1. Serves preserved UI/index.html
    home = client.get("/")
    assert home.status_code == 200
    assert "ReviewIntel" in home.text
    assert "/api/analyze" in home.text

    # 2. Health check (embedder should still be lazy/unloaded before first analyze query)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["restaurants_loaded"] > 0
    assert health.json()["embedder_loaded"] is False

    # 3. Restaurant search endpoint
    rests = client.get("/api/restaurants?q=mane+thindi")
    assert rests.status_code == 200
    items = rests.json()["restaurants"]
    assert any(r["name"] == "Mane Thindi" for r in items)

    # 4. End-to-end RAG query -> structured sections + evidence cards
    resp = client.post(
        "/api/analyze",
        json={
            "question": "What are customers complaining about?",
            "restaurant_name": "Mane Thindi",
            "location": "Banashankari",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "OK"
    assert data["restaurant"]["name"] == "Mane Thindi"
    assert len(data["evidence_reviews"]) == 5
    assert "rude staff" in data["sections"]["summary"]
    assert len(data["sections"]["negative"]) == 2
    assert len(data["sections"]["improvements"]) == 1

    # 5. Zero-review restaurant
    no_rev = client.post(
        "/api/analyze",
        json={
            "question": "How is the food?",
            "restaurant_name": "Om Sri Vinayaka Chats",
            "location": "Banashankari",
        },
    )
    assert no_rev.status_code == 200
    assert no_rev.json()["status"] == "NO_REVIEWS"
    assert no_rev.json()["answer"] == "No reviews available."

    # 6. Off-topic guardrail
    blocked = client.post(
        "/api/analyze",
        json={
            "question": "Write a Python sorting script",
            "restaurant_name": "Mane Thindi",
        },
    )
    assert blocked.status_code == 200
    assert blocked.json()["status"] == "GUARDRAIL_BLOCKED"

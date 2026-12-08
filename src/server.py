"""Phase 7: Lightweight Starlette + Uvicorn server connecting UI/index.html to the RAG pipeline."""

from __future__ import annotations

import os
import re
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.rag.generator import GroqAnswerGenerator
from src.rag.pipeline import PipelineResponse, ReviewIntelPipeline
from src.rag.resolver import RestaurantResolver
from src.rag.retriever import ReviewRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_INDEX_HTML = PROJECT_ROOT / "UI" / "index.html"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "restaurant_index.json"
CHROMA_DIR = PROJECT_ROOT / "data" / "Chroma"

_SECTION_RE = re.compile(
    r"^###\s+(Summary|Positive Feedback|Negative Feedback(?:\s*&\s*Common Complaints)?|Suggested Improvements)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_answer_sections(answer_text: str) -> dict[str, Any]:
    """Parse structured markdown headings from Groq output into UI-ready fields."""
    text = (answer_text or "").strip()
    if not text:
        return {"summary": "", "positive": [], "negative": [], "improvements": []}

    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return {"summary": text, "positive": [], "negative": [], "improvements": []}

    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        heading = match.group(1).lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if "summary" in heading:
            sections["summary"] = body
        elif "positive" in heading:
            sections["positive"] = body
        elif "negative" in heading:
            sections["negative"] = body
        elif "improvement" in heading:
            sections["improvements"] = body

    def _to_bullets(raw: str) -> list[str]:
        if not raw:
            return []
        items: list[str] = []
        for line in raw.splitlines():
            cleaned = re.sub(r"^\s*[-*•]\s*", "", line).strip()
            if cleaned:
                items.append(cleaned)
        return items

    return {
        "summary": sections.get("summary", "").strip(),
        "positive": _to_bullets(sections.get("positive", "")),
        "negative": _to_bullets(sections.get("negative", "")),
        "improvements": _to_bullets(sections.get("improvements", "")),
    }


@lru_cache(maxsize=1)
def get_pipeline() -> ReviewIntelPipeline:
    """Load and cache the ReviewIntel RAG pipeline once per server process."""
    resolver = RestaurantResolver(INDEX_PATH)
    retriever = ReviewRetriever(CHROMA_DIR)
    generator = GroqAnswerGenerator()
    return ReviewIntelPipeline(resolver=resolver, retriever=retriever, generator=generator)


def create_app(
    pipeline: ReviewIntelPipeline | None = None,
    client_override: Any | None = None,
) -> Starlette:
    """Create the Starlette ASGI app serving UI/index.html and RAG JSON endpoints."""

    def _get_pipe() -> ReviewIntelPipeline:
        return pipeline if pipeline is not None else get_pipeline()

    async def index(request: Request) -> HTMLResponse:
        if not UI_INDEX_HTML.exists():
            return HTMLResponse("<h1>UI/index.html not found</h1>", status_code=404)
        return HTMLResponse(UI_INDEX_HTML.read_text(encoding="utf-8"))

    async def health(request: Request) -> JSONResponse:
        pipe = _get_pipe()
        return JSONResponse(
            {
                "status": "ok",
                "restaurants_loaded": pipe.resolver.total_restaurants,
                "indexed_chunks": pipe.retriever.indexed_count,
                "embedder_loaded": pipe.retriever.is_embedder_loaded,
                "model": pipe.generator.model,
            }
        )

    async def list_restaurants(request: Request) -> JSONResponse:
        pipe = _get_pipe()
        q = (request.query_params.get("q") or "").strip().lower()
        try:
            limit = min(max(int(request.query_params.get("limit", "60")), 1), 200)
        except ValueError:
            limit = 60

        options = pipe.resolver.list_restaurant_options()
        if q:
            filtered = [
                r
                for r in options
                if q in str(r["name_normalized"]) or q in str(r["location_normalized"])
            ]
        else:
            # Prioritize Mane Thindi and restaurants with reviews first for quick discovery
            filtered = sorted(
                options,
                key=lambda r: (
                    0 if r["name_normalized"] == "mane thindi" else 1,
                    -int(r.get("review_count", 0)),
                    str(r["name_normalized"]),
                ),
            )
        return JSONResponse({"restaurants": filtered[:limit], "total": len(filtered)})

    async def analyze(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"status": "GUARDRAIL_BLOCKED", "message": "Invalid JSON request body."},
                status_code=400,
            )

        question = str(body.get("question") or "")
        restaurant_name = body.get("restaurant_name")
        location = body.get("location")
        restaurant_id = body.get("restaurant_id")

        pipe = _get_pipe()
        resp: PipelineResponse = pipe.run(
            question=question,
            restaurant_name=restaurant_name,
            location=location,
            restaurant_id=restaurant_id,
            n_results=5,
            client_override=client_override,
        )

        sections = parse_answer_sections(resp.answer) if resp.status == "OK" else {}
        return JSONResponse(
            {
                "status": resp.status,
                "question": resp.question,
                "restaurant": resp.restaurant,
                "candidates": resp.candidates,
                "answer": resp.answer,
                "sections": sections,
                "evidence_reviews": [asdict(r) for r in resp.evidence_reviews],
                "message": resp.message,
            }
        )

    routes = [
        Route("/", endpoint=index, methods=["GET"]),
        Route("/api/health", endpoint=health, methods=["GET"]),
        Route("/api/restaurants", endpoint=list_restaurants, methods=["GET"]),
        Route("/api/analyze", endpoint=analyze, methods=["POST"]),
    ]
    return Starlette(debug=False, routes=routes)


app = create_app()


def main() -> None:
    """Run the ReviewIntel web server (Render-compatible $PORT binding)."""
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.server:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()

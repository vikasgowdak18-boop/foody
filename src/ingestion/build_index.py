"""Phase 3: Generate FastEmbed (BAAI/bge-small-en-v1.5) embeddings and persist in ChromaDB."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastembed import TextEmbedding

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_COLLECTION_NAME = "zomato_reviews"


class FastEmbedChromaFunction(EmbeddingFunction[Documents]):
    """ChromaDB-compatible embedding function backed by FastEmbed (lazy-loaded on CPU/ONNX)."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: TextEmbedding | None = None

    def get_model(self) -> TextEmbedding:
        """Lazily load the FastEmbed ONNX model on first use to speed startup and save RAM."""
        if self._model is None:
            threads_raw = os.getenv("FASTEMBED_THREADS", "2")
            try:
                threads = max(1, int(threads_raw))
            except ValueError:
                threads = 2
            logger.info("Lazy-loading FastEmbed model '%s' (threads=%d)...", self.model_name, threads)
            self._model = TextEmbedding(model_name=self.model_name, threads=threads)
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        model = self.get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    @staticmethod
    def name() -> str:
        return "fastembed_bge_small_en_v1_5"


def _build_metadata(record: dict[str, Any]) -> dict[str, str | int | float]:
    """Convert a chunk JSON record into ChromaDB-safe metadata (no None values)."""
    rating_raw = record.get("review_rating")
    rating_num = float(rating_raw) if rating_raw is not None else -1.0
    return {
        "review_id": str(record.get("review_id", "")),
        "chunk_index": int(record.get("chunk_index", 0)),
        "total_chunks": int(record.get("total_chunks", 1)),
        "restaurant_id": str(record.get("restaurant_id", "")),
        "restaurant_name": str(record.get("restaurant_name", "")),
        "restaurant_name_normalized": str(record.get("restaurant_name_normalized", "")),
        "location": str(record.get("location", "Unknown")),
        "review_rating": rating_num,
        "review_rating_str": str(record.get("review_rating_str", "Unrated")),
        "aggregate_rate": str(record.get("aggregate_rate", "Unrated")),
        "cuisines": str(record.get("cuisines", "Unknown")),
    }


def build_chroma_index(
    chunks_jsonl: Path,
    chroma_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 512,
    stats_json: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Embed review chunks with FastEmbed and persist them into ChromaDB."""
    if not chunks_jsonl.exists() or chunks_jsonl.stat().st_size == 0:
        raise FileNotFoundError(f"Chunks file not found or empty: {chunks_jsonl}")

    chroma_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing FastEmbed model: %s", model_name)
    embedder = FastEmbedChromaFunction(model_name=model_name)

    logger.info("Connecting to persistent ChromaDB at %s", chroma_dir)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids: set[str] = set()
    if resume and collection.count() > 0:
        existing_ids = set(collection.get(include=[])["ids"])
        logger.info("Resuming: %d chunks already present in ChromaDB.", len(existing_ids))

    ids_batch: list[str] = []
    docs_batch: list[str] = []
    metas_batch: list[dict[str, str | int | float]] = []
    total_indexed = 0

    def _flush() -> None:
        nonlocal total_indexed
        if not ids_batch:
            return
        embeddings = [vec.tolist() for vec in embedder.get_model().embed(docs_batch, batch_size=256)]
        collection.upsert(
            ids=ids_batch,
            documents=docs_batch,
            embeddings=embeddings,
            metadatas=metas_batch,
        )
        total_indexed += len(ids_batch)
        if total_indexed % 5120 == 0 or total_indexed == len(ids_batch):
            logger.info("Indexed %d new chunks into ChromaDB...", total_indexed)
        ids_batch.clear()
        docs_batch.clear()
        metas_batch.clear()

    seen_total = 0
    with chunks_jsonl.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            chunk_text = str(record.get("chunk_text", "")).strip()
            if not chunk_text:
                continue
            seen_total += 1
            if limit is not None and seen_total > limit:
                break
            chunk_id = str(record["chunk_id"])
            if chunk_id in existing_ids:
                continue
            ids_batch.append(chunk_id)
            docs_batch.append(chunk_text)
            metas_batch.append(_build_metadata(record))
            if len(ids_batch) >= batch_size:
                _flush()

    _flush()

    final_count = collection.count()
    stats = {
        "model_name": model_name,
        "collection_name": collection_name,
        "chroma_dir": str(chroma_dir),
        "chunks_processed": total_indexed,
        "collection_count": final_count,
    }
    if stats_json is not None:
        stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Completed ChromaDB indexing: %d documents in '%s'", final_count, collection_name)
    return stats


def query_chroma(
    query_text: str,
    chroma_dir: Path,
    n_results: int = 5,
    where: dict[str, Any] | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Query the persistent ChromaDB collection and return formatted matches."""
    embedder = FastEmbedChromaFunction(model_name=model_name)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=collection_name, embedding_function=embedder)

    query_embedding = [vec.tolist() for vec in embedder.get_model().embed([query_text])][0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    matches: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        matches.append(
            {
                "restaurant_id": meta.get("restaurant_id"),
                "restaurant_name": meta.get("restaurant_name"),
                "location": meta.get("location"),
                "review_rating_str": meta.get("review_rating_str"),
                "aggregate_rate": meta.get("aggregate_rate"),
                "distance": round(float(dist), 4),
                "review_text": doc,
            }
        )
    return matches


def main() -> None:
    """CLI entrypoint for Phase 3 embedding & ChromaDB persistence."""
    parser = argparse.ArgumentParser(description="Build persistent ChromaDB index for ReviewIntel.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max chunks to index.")
    parser.add_argument("--no-resume", action="store_true", help="Re-index without skipping existing IDs.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent
    chunks_jsonl = root / "data" / "processed" / "review_chunks.jsonl"
    chroma_dir = root / "data" / "Chroma"
    stats_json = root / "data" / "processed" / "index_stats.json"

    stats = build_chroma_index(
        chunks_jsonl=chunks_jsonl,
        chroma_dir=chroma_dir,
        stats_json=stats_json,
        resume=not args.no_resume,
        limit=args.limit,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

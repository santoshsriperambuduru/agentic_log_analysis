"""Persistent Chroma storage for request-log and solution embeddings."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable


class PersistentVectorStore:
    """Persist request-log embeddings in a local Chroma collection."""

    # Purpose: Create a persistent Chroma client and request-log collection.
    def __init__(
        self,
        database_path: str | Path,
        embedding_model_name: str,
    ) -> None:
        """Create a persistent Chroma client and request-log collection."""
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as error:
            raise RuntimeError(
                "ChromaDB is required for vector search. Install dependencies "
                "with `python -m pip install -r requirements.txt`."
            ) from error

        database_path = Path(database_path).resolve()
        configured_path = os.environ.get("VECTOR_DB_PATH")
        self.path = (
            Path(configured_path).resolve()
            if configured_path
            else database_path.parent / "vector_store"
        )
        collection_key = hashlib.sha256(
            f"{database_path}\0{embedding_model_name}".encode("utf-8")
        ).hexdigest()[:16]
        self.client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=f"request_logs_{collection_key}",
            metadata={"hnsw:space": "cosine"},
        )

    # Purpose: Remove stale chunks and encode/upload changed documents.
    def sync(
        self,
        chunks: list[dict[str, Any]],
        encode: Callable[[list[str]], Any],
    ) -> None:
        """Remove stale chunks and encode/upload changed documents."""
        indexed = self.collection.get(include=["documents"])
        existing_documents = dict(zip(indexed["ids"], indexed["documents"]))
        current_ids = {chunk["chunk_id"] for chunk in chunks}
        stale_ids = set(indexed["ids"]) - current_ids
        if stale_ids:
            self.collection.delete(ids=sorted(stale_ids))

        changed_chunks = [
            chunk
            for chunk in chunks
            if existing_documents.get(chunk["chunk_id"]) != chunk["content"]
        ]
        if not changed_chunks:
            return

        embeddings = encode([chunk["content"] for chunk in changed_chunks])
        self.collection.upsert(
            ids=[chunk["chunk_id"] for chunk in changed_chunks],
            documents=[chunk["content"] for chunk in changed_chunks],
            metadatas=[
                {"request_id": chunk["request_id"], "kind": chunk["kind"]}
                for chunk in changed_chunks
            ],
            embeddings=embeddings.tolist(),
        )

    # Purpose: Find nearest chunks and convert distances to cosine similarities.
    def search(
        self,
        query_embedding: Any,
        result_count: int,
        kind: str | None = None,
    ) -> list[tuple[str, float]]:
        """Find nearest chunks and convert distances to cosine similarities."""
        collection_count = self.collection.count()
        if collection_count == 0 or result_count < 1:
            return []

        query: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(result_count, collection_count),
            "include": ["distances"],
        }
        if kind is not None:
            query["where"] = {"kind": kind}
        results = self.collection.query(**query)
        ids = results["ids"][0]
        distances = results["distances"][0]
        return [
            (chunk_id, 1.0 - float(distance))
            for chunk_id, distance in zip(ids, distances)
        ]

    # Purpose: Close the underlying Chroma client.
    def close(self) -> None:
        """Close the underlying Chroma client."""
        self.client.close()

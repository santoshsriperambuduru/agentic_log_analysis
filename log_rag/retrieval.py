"""Hybrid search across request-log and solution chunks."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from log_rag.database import get_db_path, list_rag_chunks
from log_rag.vector_store import PersistentVectorStore


TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
REQUEST_ID_QUERY_RE = re.compile(
    r"\brequest(?:[_\s]*id)?\s*[:#]?\s*(\d{1,12})\b",
    re.IGNORECASE,
)
LOGGER = logging.getLogger(__name__)
ENCODE_BATCH_SIZE = 64


# Purpose: Split text into normalized alphanumeric search terms.
def tokenize(text: str) -> list[str]:
    """Split text into normalized alphanumeric search terms."""
    return [token.lower() for token in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class SearchResult:
    """One ranked RAG chunk returned by the hybrid retriever."""
    chunk_id: str
    request_id: str
    kind: str
    content: str
    metadata: dict[str, Any]
    score: float


class HybridRetriever:
    """Hybrid semantic/BM25 retrieval with RRF and a cross-encoder reranker when available."""

    # Purpose: Load chunks and initialize BM25, semantic, and reranking state.
    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        db_path: str | None = None,
        candidate_count: int = 20,
        result_count: int = 3,
        vector_store: PersistentVectorStore | None = None,
    ) -> None:
        """Load chunks and initialize BM25, semantic, and reranking state."""
        if candidate_count < 1 or result_count < 1:
            raise ValueError("candidate_count and result_count must be positive")
        self.chunks = chunks if chunks is not None else list_rag_chunks(db_path)
        self.db_path = db_path
        self.vector_store = vector_store
        self.candidate_count = candidate_count
        self.result_count = result_count
        self._lock = threading.Lock()
        self._embedding_model = None
        self._reranker_model = None
        self._model_attempted = False
        self._reranker_attempted = False
        self._vector_store_ready = False
        self._tokens = [tokenize(chunk["content"]) for chunk in self.chunks]
        self._avg_doc_length = sum(map(len, self._tokens)) / max(1, len(self._tokens))
        self._document_frequency: dict[str, int] = {}
        for doc in self._tokens:
            for term in set(doc):
                self._document_frequency[term] = self._document_frequency.get(term, 0) + 1

    # Purpose: Reload database chunks and preserve loaded model instances.
    def refresh(self) -> None:
        """Reload database chunks and preserve loaded model instances."""
        embedding_model = self._embedding_model
        reranker_model = self._reranker_model
        model_attempted = self._model_attempted
        reranker_attempted = self._reranker_attempted
        vector_store = self.vector_store
        updated_chunks = list_rag_chunks(self.db_path)
        self.__init__(
            updated_chunks,
            db_path=self.db_path,
            candidate_count=self.candidate_count,
            result_count=self.result_count,
            vector_store=vector_store,
        )
        self._embedding_model = embedding_model
        self._reranker_model = reranker_model
        self._model_attempted = model_attempted
        self._reranker_attempted = reranker_attempted
        if embedding_model is not None:
            self._sync_vector_store()

    # Purpose: Create or update the persistent vector store from current chunks.
    def _sync_vector_store(self) -> None:
        """Create or update the persistent vector store from current chunks."""
        if self._embedding_model is None:
            return
        if self.vector_store is None:
            model_name = os.getenv(
                "RAG_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
            database_path = Path(self.db_path or get_db_path()).resolve()
            self.vector_store = PersistentVectorStore(
                database_path=database_path,
                embedding_model_name=model_name,
            )
        self.vector_store.sync(
            self.chunks,
            lambda texts: self._embedding_model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=ENCODE_BATCH_SIZE,
                show_progress_bar=False,
            ),
        )
        self._vector_store_ready = True

    # Purpose: Load embedding and reranking models lazily with offline fallbacks.
    def _models(self) -> tuple[Any, Any]:
        """Load embedding and reranking models lazily with offline fallbacks."""
        if (
            not self._model_attempted
            or (os.getenv("RAG_RERANKER_MODEL") and not self._reranker_attempted)
            or (self._embedding_model is not None and not self._vector_store_ready)
        ):
            with self._lock:
                if not self._model_attempted:
                    self._model_attempted = True
                    model_name = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
                    allow_downloads = os.getenv("RAG_ALLOW_MODEL_DOWNLOADS", "").lower() in {
                        "1",
                        "true",
                        "yes",
                    }
                    try:
                        from sentence_transformers import SentenceTransformer
                        import torch

                        if not torch.cuda.is_available():
                            torch.set_num_threads(min(torch.get_num_threads(), 4))
                        self._embedding_model = SentenceTransformer(
                            model_name,
                            local_files_only=not allow_downloads,
                        )
                    except (ImportError, OSError, RuntimeError, ValueError) as error:
                        self._embedding_model = None
                        LOGGER.warning(
                            "Embedding model unavailable; using the offline semantic fallback: %s",
                            error,
                        )
                    if self._embedding_model is not None:
                        self._sync_vector_store()
                elif self._embedding_model is not None and not self._vector_store_ready:
                    self._sync_vector_store()
                reranker_name = os.getenv("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                if not self._reranker_attempted:
                    self._reranker_attempted = True
                    try:
                        from sentence_transformers import CrossEncoder

                        allow_downloads = os.getenv("RAG_ALLOW_MODEL_DOWNLOADS", "").lower() in {
                            "1",
                            "true",
                            "yes",
                        }
                        self._reranker_model = CrossEncoder(
                            reranker_name,
                            local_files_only=not allow_downloads,
                        )
                    except (ImportError, OSError, RuntimeError, ValueError) as error:
                        self._reranker_model = None
                        LOGGER.warning(
                            "Cross-encoder unavailable; ranking fused candidates by RRF: %s",
                            error,
                        )
        return self._embedding_model, self._reranker_model

    # Purpose: Calculate a BM25 lexical score for every document.
    def _bm25_scores(self, query_terms: list[str]) -> list[float]:
        """Calculate a BM25 lexical score for every document."""
        total_docs = max(len(self._tokens), 1)
        scores: list[float] = []
        for doc in self._tokens:
            frequencies: dict[str, int] = {}
            for term in doc:
                frequencies[term] = frequencies.get(term, 0) + 1
            score = 0.0
            for term in query_terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = self._document_frequency.get(term, 0)
                inverse_frequency = max(0.0, math.log(1 + (total_docs - df + 0.5) / (df + 0.5)))
                length_norm = tf + 1.5 * (1 - 0.75 + 0.75 * len(doc) / max(self._avg_doc_length, 1))
                score += inverse_frequency * tf * 2.5 / length_norm
            scores.append(score)
        return scores

    # Purpose: Calculate semantic scores with vectors or the offline fallback.
    def _semantic_scores(
        self,
        query: str,
        query_terms: list[str],
        eligible_indices: list[int],
        kind: str | None,
    ) -> list[float]:
        """Calculate semantic scores with vectors or the offline fallback."""
        embedding_model, _ = self._models()
        if embedding_model is not None and self.vector_store is not None:
            query_embedding = embedding_model.encode(
                [query],
                normalize_embeddings=True,
                batch_size=1,
                show_progress_bar=False,
            )[0]
            scores = [-2.0] * len(self.chunks)
            chunk_indices = {
                self.chunks[index]["chunk_id"]: index for index in eligible_indices
            }
            semantic_hits = self.vector_store.search(
                query_embedding,
                result_count=min(self.candidate_count, len(eligible_indices)),
                kind=kind,
            )
            for chunk_id, score in semantic_hits:
                index = chunk_indices.get(chunk_id)
                if index is not None:
                    scores[index] = score
            return scores

        # Offline fallback keeps retrieval usable before an embedding model is downloaded.
        expanded_terms = set(query_terms)
        synonyms = {
            "failed": {"failure", "error", "unsuccessful"},
            "failure": {"failed", "error", "unsuccessful"},
            "error": {"failed", "failure", "issue"},
            "stuck": {"pending", "waiting", "blocked"},
            "waiting": {"stuck", "pending"},
            "complete": {"completed", "successful", "success"},
            "successful": {"complete", "completed", "success"},
            "request": {"job", "upload", "process"},
        }
        for term in query_terms:
            expanded_terms.update(synonyms.get(term, set()))
        return [
            sum(1.0 for term in set(doc) if term in expanded_terms) / max(len(set(doc)) ** 0.5, 1.0)
            for doc in self._tokens
        ]

    # Purpose: Search logs or solutions using lexical and semantic ranking.
    def search(self, query: str, kind: str | None = None) -> list[SearchResult]:
        """Search logs or solutions using lexical and semantic ranking."""
        if not query.strip() or not self.chunks:
            return []
        eligible_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if kind is None or chunk["kind"] == kind
        ]
        if not eligible_indices:
            return []

        query_terms = tokenize(query)
        bm25_scores = self._bm25_scores(query_terms)
        semantic_scores = self._semantic_scores(
            query,
            query_terms,
            eligible_indices,
            kind,
        )
        bm25_order = self._rank(eligible_indices, bm25_scores)
        semantic_order = self._rank(
            [index for index in eligible_indices if semantic_scores[index] > -2.0],
            semantic_scores,
        )
        fused_scores = self._reciprocal_rank_fusion(bm25_order, semantic_order)
        exact_indices = self._exact_request_indices(query, eligible_indices)
        candidates = self._candidate_indices(eligible_indices, exact_indices, fused_scores)
        candidates = self._rerank_candidates(
            query,
            candidates,
            exact_indices,
            fused_scores,
            bm25_scores,
            semantic_scores,
        )
        return self._build_results(candidates, fused_scores)

    # Purpose: Return indices ordered from highest to lowest score.
    @staticmethod
    def _rank(indices: list[int], scores: list[float]) -> list[int]:
        """Return indices ordered from highest to lowest score."""
        return sorted(indices, key=lambda index: scores[index], reverse=True)

    # Purpose: Fuse several rankings using reciprocal rank scores.
    @staticmethod
    def _reciprocal_rank_fusion(*rankings: list[int]) -> dict[int, float]:
        """Fuse several rankings using reciprocal rank scores."""
        rank_constant = 60
        fused_scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking, start=1):
                fused_scores[index] = fused_scores.get(index, 0.0) + 1 / (
                    rank_constant + rank
                )
        return fused_scores

    # Purpose: Find documents whose request IDs exactly match the query.
    def _exact_request_indices(
        self,
        query: str,
        eligible_indices: list[int],
    ) -> list[int]:
        """Find documents whose request IDs exactly match the query."""
        request_ids = set(REQUEST_ID_QUERY_RE.findall(query))
        return [
            index
            for index in eligible_indices
            if self.chunks[index]["kind"] == "log"
            and self.chunks[index]["request_id"] in request_ids
        ]

    # Purpose: Combine exact matches with the top reciprocal-rank candidates.
    def _candidate_indices(
        self,
        eligible_indices: list[int],
        exact_indices: list[int],
        fused_scores: dict[int, float],
    ) -> list[int]:
        """Combine exact matches with the top reciprocal-rank candidates."""
        eligible_set = set(eligible_indices)
        fused_order = sorted(
            (index for index in fused_scores if index in eligible_set),
            key=fused_scores.get,
            reverse=True,
        )
        return list(dict.fromkeys(exact_indices + fused_order))[: self.candidate_count]

    # Purpose: Rerank candidates with a cross-encoder or fused lexical scores.
    def _rerank_candidates(
        self,
        query: str,
        candidates: list[int],
        exact_indices: list[int],
        fused_scores: dict[int, float],
        bm25_scores: list[float],
        semantic_scores: list[float],
    ) -> list[int]:
        """Rerank candidates with a cross-encoder or fused lexical scores."""
        exact_index_set = set(exact_indices)
        _, reranker = self._models()
        if reranker is not None:
            pairs = [[query, self.chunks[index]["content"]] for index in candidates]
            rerank_scores = reranker.predict(pairs)
            scores_by_index = {
                index: float(score) for index, score in zip(candidates, rerank_scores)
            }
            candidates.sort(
                key=lambda index: (
                    index in exact_index_set,
                    scores_by_index[index],
                ),
                reverse=True,
            )
            return candidates

        candidates.sort(
            key=lambda index: (
                index in exact_index_set,
                fused_scores[index],
                bm25_scores[index],
                semantic_scores[index],
            ),
            reverse=True,
        )
        return candidates

    # Purpose: Convert ranked chunk indices into public search-result objects.
    def _build_results(
        self,
        candidates: list[int],
        fused_scores: dict[int, float],
    ) -> list[SearchResult]:
        """Convert ranked chunk indices into public search-result objects."""
        return [
            SearchResult(
                chunk_id=self.chunks[index]["chunk_id"],
                request_id=self.chunks[index]["request_id"],
                kind=self.chunks[index]["kind"],
                content=self.chunks[index]["content"],
                metadata=json.loads(self.chunks[index]["metadata_json"]),
                score=float(fused_scores[index]),
            )
            for index in candidates[: self.result_count]
        ]

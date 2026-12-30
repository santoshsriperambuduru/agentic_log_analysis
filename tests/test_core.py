from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy

from log_rag.agent import create_agent
from log_rag.database import (
    append_conversation_message,
    clear_conversation_messages,
    count_by_status,
    count_failed,
    database_connection,
    get_request,
    initialize_database,
    list_conversation_messages,
    list_rag_chunks,
    list_requests_by_user,
    save_solution,
    upsert_log_chunk,
)
from log_rag.llm import OpenAIResponseGenerator
from log_rag.memory import ConversationMemory, InMemoryStore
from log_rag.mcp_client import MCPDatabaseClient
from log_rag.retrieval import HybridRetriever
from log_rag.reindex import reindex_logs
from log_rag.vector_store import PersistentVectorStore


class FakeMCPClient:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.calls: list[str] = []
        self.count_arguments: list[tuple[str, str | None, str | None]] = []

    def lookup_request(self, request_id: str):
        self.calls.append("lookup")
        return get_request(request_id, self.db_path)

    def lookup_requests_by_user(self, user_id: str):
        self.calls.append("user_lookup")
        return list_requests_by_user(user_id, self.db_path)

    def count_failed(
        self,
        dataset_name: str | None = None,
        comment_contains: str | None = None,
    ) -> int:
        return self.count_requests(
            "SPARK_PROCESS_FAILED",
            dataset_name,
            comment_contains,
        )

    def count_requests(
        self,
        status: str,
        dataset_name: str | None = None,
        comment_contains: str | None = None,
    ) -> int:
        self.calls.append("count")
        self.count_arguments.append((status, dataset_name, comment_contains))
        return count_by_status(
            status,
            dataset_name,
            self.db_path,
            comment_contains,
        )


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.encoded_batch_sizes: list[int] = []

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool,
        batch_size: int,
        show_progress_bar: bool,
    ):
        self.encoded_batch_sizes.append(len(texts))
        return numpy.ones((len(texts), 3))


class FakeVectorStore:
    def __init__(self) -> None:
        self.documents: dict[str, str] = {}
        self.embeddings: dict[str, numpy.ndarray] = {}
        self.search_calls: list[dict] = []

    def sync(self, chunks, encode) -> None:
        current_ids = {chunk["chunk_id"] for chunk in chunks}
        self.documents = {
            chunk_id: content
            for chunk_id, content in self.documents.items()
            if chunk_id in current_ids
        }
        self.embeddings = {
            chunk_id: embedding
            for chunk_id, embedding in self.embeddings.items()
            if chunk_id in current_ids
        }
        changed = [
            chunk for chunk in chunks
            if self.documents.get(chunk["chunk_id"]) != chunk["content"]
        ]
        if changed:
            encoded = encode([chunk["content"] for chunk in changed])
            for chunk, embedding in zip(changed, encoded):
                self.documents[chunk["chunk_id"]] = chunk["content"]
                self.embeddings[chunk["chunk_id"]] = embedding

    def search(self, query_embedding, result_count: int, kind: str | None = None):
        self.search_calls.append({"result_count": result_count, "kind": kind})
        ranked = sorted(
            self.embeddings,
            key=lambda chunk_id: float(
                numpy.dot(self.embeddings[chunk_id], query_embedding)
            ),
            reverse=True,
        )
        return [
            (chunk_id, float(numpy.dot(self.embeddings[chunk_id], query_embedding)))
            for chunk_id in ranked[:result_count]
        ]


class FakeResponseGenerator:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, question: str, evidence: dict, conversation: list[dict[str, str]]):
        self.calls.append(
            {"question": question, "evidence": evidence, "conversation": conversation}
        )
        if "failed_request_count" in evidence["mcp"]:
            count = evidence["mcp"]["failed_request_count"]
            dataset = evidence["mcp"]["dataset_name"]
            scope = f" for dataset `{dataset}`" if dataset else ""
            return {
                "answer": f"There are **{count} failed requests**{scope}.",
                "recommended_solution": None,
            }
        if "user_requests" in evidence["mcp"]:
            count = len(evidence["mcp"]["user_requests"])
            return {
                "answer": f"Found {count} request(s) for user `{evidence['mcp']['user_id']}`.",
                "recommended_solution": None,
            }
        record = evidence["request"]
        if record:
            answer = (
                f"Request **{record['request_id']}** is **{record['status']}**: "
                f"{record['comments']}"
            )
            recommendation = None
            if record["status"] in {"SPARK_PROCESS_FAILED", "SPARK_PROCESS_STUCK"}:
                matching_prior = next(
                    (
                        item
                        for item in evidence["prior_solutions"]
                        if item.get("metadata", {}).get("status", item.get("status"))
                        == record["status"]
                    ),
                    None,
                )
                recommendation = (
                    matching_prior["content"]
                    if matching_prior
                    else "Review executor memory and shuffle sizing before retrying."
                )
        elif evidence["mcp"].get("found") is False:
            answer = f"Request {evidence['mcp']['request_id']} was not found."
            recommendation = None
        else:
            answer = "Answer generated from retrieved RAG evidence."
            recommendation = None
        return {"answer": answer, "recommended_solution": recommendation}


class RequestLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "requests.db")
        initialize_database(self.db_path, seed_count=1000)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_agent(
        self,
        retriever: HybridRetriever,
        mcp_client: FakeMCPClient,
        llm: Any,
        long_term_memory: InMemoryStore | None = None,
    ):
        """Create an agent for a test with the common test dependencies."""
        return create_agent(
            retriever=retriever,
            mcp_client=mcp_client,
            memory=ConversationMemory(),
            long_term_memory=long_term_memory or InMemoryStore(),
            db_path=self.db_path,
            llm=llm,
        )

    def test_seed_creates_one_structured_log_chunk_per_request(self) -> None:
        chunks = list_rag_chunks(self.db_path)
        self.assertEqual(len(chunks), 1000)
        self.assertEqual(len({chunk["request_id"] for chunk in chunks}), 1000)
        self.assertEqual(get_request("2", self.db_path)["comments"], "Out of memory issue on the executor")

    def test_reindex_updates_existing_log_chunks(self) -> None:
        with database_connection(self.db_path) as connection:
            connection.execute(
                "UPDATE requests SET comments = ? WHERE request_id = ?",
                ("Updated request comment", "2"),
            )

        indexed_count = reindex_logs(self.db_path)

        chunks = list_rag_chunks(self.db_path)
        request_chunk = next(
            chunk for chunk in chunks if chunk["chunk_id"] == "log:2"
        )
        self.assertEqual(indexed_count, 1000)
        self.assertIn("Updated request comment", request_chunk["content"])

    def test_conversation_history_persists_and_can_be_cleared(self) -> None:
        append_conversation_message("user", "What happened to request 999?", self.db_path)
        append_conversation_message(
            "assistant",
            "Request 999 completed successfully.",
            self.db_path,
        )

        restored_history = list_conversation_messages(self.db_path)

        self.assertEqual(
            restored_history,
            [
                {"role": "user", "content": "What happened to request 999?"},
                {"role": "assistant", "content": "Request 999 completed successfully."},
            ],
        )
        clear_conversation_messages(self.db_path)
        self.assertEqual(list_conversation_messages(self.db_path), [])

    def test_solution_updates_database_and_adds_rag_chunk(self) -> None:
        save_solution("2", "Increase executor memory after reviewing shuffle size.", self.db_path)
        chunks = list_rag_chunks(self.db_path)
        solution_chunk = next(chunk for chunk in chunks if chunk["chunk_id"] == "solution:2")
        self.assertIn("Increase executor memory", solution_chunk["content"])
        self.assertEqual(get_request("2", self.db_path)["solution"], "Increase executor memory after reviewing shuffle size.")

    def test_retriever_refresh_only_encodes_new_or_changed_chunks(self) -> None:
        embedding_model = FakeEmbeddingModel()
        vector_store = FakeVectorStore()
        chunks = list_rag_chunks(self.db_path)
        vector_store.sync(
            chunks,
            lambda texts: embedding_model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=False,
            ),
        )
        embedding_model.encoded_batch_sizes.clear()
        retriever = HybridRetriever(
            chunks,
            db_path=self.db_path,
            vector_store=vector_store,
        )
        retriever._embedding_model = embedding_model
        retriever._model_attempted = True
        retriever._reranker_attempted = True

        save_solution("2", "Increase executor memory after reviewing shuffle size.", self.db_path)
        retriever.refresh()

        self.assertEqual(embedding_model.encoded_batch_sizes, [1])
        self.assertEqual(len(vector_store.documents), 1001)

    def test_semantic_search_queries_persistent_vector_store(self) -> None:
        chunks = list_rag_chunks(self.db_path)
        vector_store = FakeVectorStore()
        embedding_model = FakeEmbeddingModel()
        vector_store.sync(
            chunks,
            lambda texts: embedding_model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=False,
            ),
        )
        retriever = HybridRetriever(
            chunks,
            db_path=self.db_path,
            vector_store=vector_store,
        )
        retriever._embedding_model = embedding_model
        retriever._model_attempted = True
        retriever._reranker_attempted = True

        results = retriever.search("Why did request 2 fail?")

        self.assertEqual(results[0].request_id, "2")
        self.assertEqual(len(vector_store.search_calls), 1)
        self.assertLessEqual(vector_store.search_calls[0]["result_count"], 20)

    def test_chroma_vector_store_persists_embeddings(self) -> None:
        chunks = list_rag_chunks(self.db_path)[:2]
        vectors = numpy.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        encoder = lambda texts: vectors[: len(texts)]
        store = PersistentVectorStore(self.db_path, "test-embedding-model")
        try:
            store.sync(chunks, encoder)
            reopened_store = PersistentVectorStore(
                self.db_path,
                "test-embedding-model",
            )
            try:
                results = reopened_store.search(
                    numpy.array([1.0, 0.0, 0.0]),
                    result_count=1,
                )
            finally:
                reopened_store.close()
            self.assertEqual(results[0][0], chunks[0]["chunk_id"])
            self.assertAlmostEqual(results[0][1], 1.0, places=5)
        finally:
            store.close()

    def test_failed_count_is_exact_for_dataset(self) -> None:
        self.assertEqual(count_failed("rds_db.test1", self.db_path), 1)

    def test_user_lookup_returns_exact_sqlite_records(self) -> None:
        rows = list_requests_by_user("u870931", self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["request_id"], "999")
        self.assertEqual(rows[0]["dataset_name"], "rds_db.finance")

    def test_mcp_client_returns_user_rows_from_sqlite(self) -> None:
        rows = MCPDatabaseClient(self.db_path).lookup_requests_by_user("u870931")
        self.assertEqual([row["request_id"] for row in rows], ["999"])

    def test_mcp_client_counts_stuck_requests(self) -> None:
        actual = MCPDatabaseClient(self.db_path).count_requests(
            "SPARK_PROCESS_STUCK"
        )
        expected = count_by_status("SPARK_PROCESS_STUCK", db_path=self.db_path)
        self.assertEqual(actual, expected)

    def test_agent_uses_mcp_for_all_requests_by_user(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )
        with patch.object(agent.retriever, "search") as search:
            answer = agent.answer("Give all requests related to u870931")

        search.assert_not_called()
        self.assertIn("Request ID", answer["answer"])
        self.assertIn("999", answer["answer"])
        self.assertIn("rds_db.finance", answer["answer"])
        self.assertEqual(answer["source"], "MCP/SQLite exact user lookup")
        self.assertEqual(client.calls, ["user_lookup"])

    def test_exact_request_falls_back_to_mcp_when_rag_has_no_hit(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever([], db_path=self.db_path),
            client,
            generator,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            answer = agent.answer("What happened to request 1?")
        self.assertIn("SPARK_PROCESS_COMPLETE", answer["answer"])
        self.assertEqual(answer["source"], "MCP/SQLite fallback")
        self.assertEqual(client.calls, ["lookup"])
        self.assertEqual(generator.calls[0]["evidence"]["request"]["request_id"], "1")

    def test_hybrid_search_returns_exact_request_evidence(self) -> None:
        chunks = list_rag_chunks(self.db_path)
        retriever = HybridRetriever(chunks, candidate_count=20, result_count=3)
        with patch.object(retriever, "_models", return_value=(None, None)):
            results = retriever.search("Why did request 2 fail?")
        self.assertEqual(results[0].request_id, "2")
        self.assertLessEqual(len(results), 3)

    def test_agent_uses_mcp_for_exact_aggregate(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            answer = agent.answer("How many requests failed for dataset rds_db.test1?")
        self.assertIn("1 failed requests", answer["answer"])
        self.assertEqual(client.calls, ["count"])
        self.assertEqual(generator.calls, [])

    def test_agent_counts_matching_failure_comments_without_calling_llm(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )

        answer = agent.answer("How many requests failed with out of memory issue?")

        self.assertIn("matching `out of memory issue`", answer["answer"])
        self.assertEqual(client.calls, ["count"])
        self.assertEqual(generator.calls, [])

    def test_agent_counts_stuck_requests_across_all_datasets(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )

        answer = agent.answer("How many requests are stuck?")

        self.assertIn("stuck requests** across all datasets", answer["answer"])
        self.assertEqual(
            client.count_arguments,
            [("SPARK_PROCESS_STUCK", None, None)],
        )
        self.assertEqual(generator.calls, [])

    def test_follow_up_uses_short_term_memory_for_request_id(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            agent.answer("What happened to request 2?")
            follow_up = agent.answer("Why did it fail?")
        self.assertIn("Request **2**", follow_up["answer"])
        self.assertIn(
            "What happened to request 2?",
            [message["content"] for message in generator.calls[1]["conversation"]],
        )

    def test_failed_request_generates_and_indexes_recommendation(self) -> None:
        client = FakeMCPClient(self.db_path)
        generator = FakeResponseGenerator()
        memory = InMemoryStore()
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
            long_term_memory=memory,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            answer = agent.answer("Why did request 2 fail?")
        self.assertIn("Out of memory", answer["answer"])
        self.assertIn("Recommended next step", answer["answer"])
        self.assertTrue(any(chunk["chunk_id"] == "solution:2" for chunk in list_rag_chunks(self.db_path)))
        self.assertIn("Out of memory", generator.calls[0]["evidence"]["request"]["comments"])
        self.assertEqual(
            memory.get("solution:2")["content"],
            answer["solution_saved"],
        )

    def test_llm_receives_prior_solution_as_recommendation_context(self) -> None:
        save_solution("2", "Verified executor capacity adjustment.", self.db_path)
        with database_connection(self.db_path) as connection:
            record = get_request("4", self.db_path)
            record["status"] = "SPARK_PROCESS_FAILED"
            record["comments"] = "Executor out of memory during shuffle"
            connection.execute(
                "UPDATE requests SET status = ?, comments = ? WHERE request_id = ?",
                (record["status"], record["comments"], record["request_id"]),
            )
            upsert_log_chunk(connection, record)

        generator = FakeResponseGenerator()
        client = FakeMCPClient(self.db_path)
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            answer = agent.answer("Why did request 4 fail?")

        self.assertIn("Verified executor capacity adjustment", answer["answer"])
        self.assertTrue(
            any(
                item["request_id"] == "2"
                for item in generator.calls[0]["evidence"]["prior_solutions"]
            )
        )

    def test_long_term_memory_solutions_are_included_in_llm_context(self) -> None:
        memory = InMemoryStore()
        memory.put(
            "solution:77",
            {
                "request_id": "77",
                "status": "SPARK_PROCESS_FAILED",
                "content": "Verified solution from long-term memory.",
            },
        )
        generator = FakeResponseGenerator()
        client = FakeMCPClient(self.db_path)
        agent = self.make_agent(
            HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            client,
            generator,
            long_term_memory=memory,
        )
        with patch.object(agent.retriever, "_models", return_value=(None, None)):
            answer = agent.answer("Why did request 2 fail?")

        self.assertIn("Verified solution from long-term memory.", answer["answer"])
        self.assertTrue(
            any(
                item["request_id"] == "77"
                for item in generator.calls[0]["evidence"]["prior_solutions"]
            )
        )

    def test_create_agent_uses_simple_configuration(self) -> None:
        retriever = HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path)
        short_term = ConversationMemory()
        long_term = InMemoryStore()
        generator = FakeResponseGenerator()
        client = FakeMCPClient(self.db_path)

        agent = create_agent(
            retriever=retriever,
            mcp_client=client,
            llm=generator,
            system_prompt="Simple request-log prompt",
            memory=short_term,
            long_term_memory=long_term,
            db_path=self.db_path,
        )

        with patch.object(retriever, "_models", return_value=(None, None)):
            result = agent.answer("What happened to request 1?")

        self.assertEqual(agent.system_prompt, "Simple request-log prompt")
        self.assertIn("SPARK_PROCESS_COMPLETE", result["answer"])
        self.assertIs(agent.mcp, client)

    def test_agent_uses_injected_llm_and_prompt(self) -> None:
        short_term = ConversationMemory()
        long_term = InMemoryStore()
        generator = FakeResponseGenerator()

        agent = create_agent(
            retriever=HybridRetriever(list_rag_chunks(self.db_path), db_path=self.db_path),
            mcp_client=FakeMCPClient(self.db_path),
            memory=short_term,
            long_term_memory=long_term,
            db_path=self.db_path,
            llm=generator,
            system_prompt="Custom request-log rules",
        )

        self.assertEqual(agent.system_prompt, "Custom request-log rules")
        self.assertIs(agent.llm, generator)
        self.assertEqual(generator.calls, [])

    def test_openai_generator_requires_key_and_formats_api_call(self) -> None:
        generator = OpenAIResponseGenerator(model="test-model")
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY is not set"):
                generator.generate("question", {}, [])

        completion = MagicMock()
        completion.choices[0].message.content = (
            '{"answer":"Request 2 failed.","recommended_solution":"Review memory."}'
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = completion
        evidence = {"rag_chunks": [{"request_id": "2", "content": "Out of memory"}]}
        with patch("openai.OpenAI", return_value=fake_client):
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
                result = generator.generate("Why did request 2 fail?", evidence, [])
        self.assertEqual(result["answer"], "Request 2 failed.")
        self.assertEqual(result["recommended_solution"], "Review memory.")
        call = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["model"], "test-model")
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("Out of memory", call["messages"][-1]["content"])

    def test_memory_summarizes_and_trims_over_budget_context(self) -> None:
        memory = ConversationMemory(max_tokens=12, summarize_at=8)
        for index in range(8):
            memory.add("user", f"message {index} has several extra words")
        context = memory.get_context()
        self.assertTrue(memory.summary.startswith("Earlier conversation:"))
        self.assertLessEqual(memory.token_estimate(context), memory.max_tokens)

    def test_memory_summarizes_old_messages_at_2000_tokens(self) -> None:
        memory = ConversationMemory()
        memory.add("user", "important detail " * 1200)
        memory.add("assistant", "Keep this recent message.")

        context = memory.get_context()

        self.assertTrue(memory.summary.startswith("Earlier conversation:"))
        self.assertEqual(list(memory.messages), [
            {"role": "assistant", "content": "Keep this recent message."}
        ])
        self.assertLessEqual(memory.token_estimate(context), memory.max_tokens)


if __name__ == "__main__":
    unittest.main()

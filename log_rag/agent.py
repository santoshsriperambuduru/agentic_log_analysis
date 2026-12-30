"""A simple agent that answers questions about request logs."""

from __future__ import annotations

from typing import Any

from log_rag.agent_utils import (
    EvidenceSelection,
    FAILED_STATUSES,
    extract_dataset_name,
    extract_failure_detail,
    extract_request_id,
    extract_user_id,
    format_user_requests,
    requested_count_status,
    recent_request_id,
    record_from_result,
)
from log_rag.database import database_connection, save_solution, upsert_log_chunk
from log_rag.llm import SYSTEM_PROMPT, OpenAIResponseGenerator
from log_rag.memory import (
    ConversationMemory,
    InMemoryStore,
    LONG_TERM_MEMORY,
)
from log_rag.retrieval import HybridRetriever, SearchResult


class RequestLogAgent:
    """Answer questions using RAG, MCP, memory, and an LLM."""

    def __init__(
        self,
        retriever: HybridRetriever,
        mcp_client: Any,
        memory: ConversationMemory,
        long_term_memory: InMemoryStore,
        db_path: str | None = None,
        llm: Any | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Set up the agent's four main parts."""
        self.retriever = retriever
        self.mcp = mcp_client
        self.memory = memory
        self.long_term_memory = long_term_memory
        self.db_path = db_path
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.llm = llm or OpenAIResponseGenerator(system_prompt=self.system_prompt)

    def answer(self, question: str) -> dict[str, Any]:
        """Answer one question."""
        previous_messages = list(self.memory.messages)
        self.memory.add("user", question)
        conversation = self.memory.get_context()

        if conversation and conversation[-1]["content"] == question:
            conversation = conversation[:-1]

        request_id = (
            extract_request_id(question)
            or recent_request_id(previous_messages)
            or extract_request_id(self.memory.summary)
        )
        user_id = extract_user_id(question)
        dataset = extract_dataset_name(question)
        failure_detail = extract_failure_detail(question)
        count_status = requested_count_status(question)
        count_only = count_status is not None
        user_only = bool(user_id and not request_id and not count_only)

        results = [] if count_only or user_only else self.retriever.search(question)
        evidence = self._find_evidence(
            results,
            request_id,
            user_id,
            dataset,
            failure_detail,
            count_status,
            user_only,
        )

        if count_only:
            count = evidence.mcp_evidence["request_count"]
            status_name = (
                "stuck"
                if count_status == "SPARK_PROCESS_STUCK"
                else "failed"
            )
            answer = f"There are **{count} {status_name} requests**"
            if failure_detail:
                answer += f" matching `{failure_detail}`"
            if dataset:
                answer += f" for dataset `{dataset}`"
            else:
                answer += " across all datasets"
            answer += "."
            self.memory.add("assistant", answer)
            self.memory.get_context()
            return {
                "answer": answer,
                "source": evidence.source,
                "results": evidence.matched,
                "solution_saved": None,
            }

        generated = self.llm.generate(
            question=question,
            evidence={
                "source": evidence.source,
                "request": evidence.log_record,
                "rag_chunks": [
                    {
                        "request_id": item.request_id,
                        "kind": item.kind,
                        "content": item.content,
                        "metadata": item.metadata,
                    }
                    for item in evidence.matched
                ],
                "prior_solutions": self._find_prior_solutions(evidence),
                "existing_solution": self._get_saved_solution(request_id),
                "mcp": evidence.mcp_evidence,
            },
            conversation=conversation,
        )

        answer = generated["answer"]
        if user_only:
            answer += "\n\n" + format_user_requests(
                user_id,
                evidence.mcp_evidence["user_requests"],
            )

        saved = self._save_recommendation(
            evidence,
            generated["recommended_solution"],
            request_id,
        )
        if saved:
            answer += f"\n\n**Recommended next step:** {saved}"

        self.memory.add("assistant", answer)
        self.memory.get_context()

        return {
            "answer": answer,
            "source": evidence.source,
            "results": evidence.matched,
            "solution_saved": saved,
        }

    def _find_evidence(
        self,
        results: list[SearchResult],
        request_id: str | None,
        user_id: str | None,
        dataset: str | None,
        failure_detail: str | None,
        count_status: str | None,
        user_only: bool,
    ) -> EvidenceSelection:
        """Find the smallest evidence set that answers the question."""
        if count_status:
            return EvidenceSelection(
                source="MCP/SQLite exact count",
                mcp_evidence={
                    "request_count": self.mcp.count_requests(
                        count_status,
                        dataset,
                        failure_detail,
                    ),
                    "status": count_status,
                    "dataset_name": dataset,
                    "comment_contains": failure_detail,
                },
            )

        if user_only and user_id:
            return EvidenceSelection(
                source="MCP/SQLite exact user lookup",
                mcp_evidence={
                    "user_id": user_id,
                    "user_requests": self.mcp.lookup_requests_by_user(user_id),
                },
            )

        if request_id:
            matched = [
                item for item in results
                if item.request_id == request_id
            ]
            if matched:
                matched.sort(key=lambda item: item.kind != "log")
                return EvidenceSelection(
                    source="RAG",
                    matched=matched,
                    log_record=record_from_result(matched[0]),
                )

            record = self.mcp.lookup_request(request_id)
            if record:
                with database_connection(self.db_path) as connection:
                    upsert_log_chunk(connection, record)
                self.retriever.refresh()
                return EvidenceSelection(
                    source="MCP/SQLite fallback",
                    log_record=record,
                )

            return EvidenceSelection(
                source="MCP/SQLite fallback",
                mcp_evidence={"request_id": request_id, "found": False},
            )

        if results:
            return EvidenceSelection(source="RAG", matched=results)
        return EvidenceSelection(source="No matching records")

    def _find_prior_solutions(
        self,
        evidence: EvidenceSelection,
    ) -> list[dict[str, Any]]:
        """Find known solutions for a failed or stuck request."""
        record = evidence.log_record
        if not record or record["status"] not in FAILED_STATUSES:
            return []

        matches = self.retriever.search(
            f"{record['status']} {record['comments']} prior resolution",
            kind="solution",
        )
        prior = [
            {
                "request_id": item.request_id,
                "content": item.content,
                "metadata": item.metadata,
            }
            for item in matches
        ]

        for key, value in self.long_term_memory.items():
            if (
                key.startswith("solution:")
                and isinstance(value, dict)
                and value.get("status") == record["status"]
            ):
                prior.append(value)
        return prior

    def _get_saved_solution(self, request_id: str | None) -> str | None:
        """Get the saved solution for this request."""
        if not request_id:
            return None
        value = self.long_term_memory.get(f"solution:{request_id}")
        return value.get("content") if isinstance(value, dict) else None

    def _save_recommendation(
        self,
        evidence: EvidenceSelection,
        recommendation: str | None,
        request_id: str | None,
    ) -> str | None:
        """Save a new recommendation and make it searchable."""
        record = evidence.log_record
        if (
            not record
            or record["status"] not in FAILED_STATUSES
            or not recommendation
            or not request_id
            or recommendation == record.get("solution")
        ):
            return None

        save_solution(request_id, recommendation, self.db_path)
        self.long_term_memory.put(
            f"solution:{request_id}",
            {
                "request_id": request_id,
                "status": record["status"],
                "content": recommendation,
            },
        )
        self.retriever.refresh()
        return recommendation


def create_agent(
    retriever: HybridRetriever,
    mcp_client: Any,
    memory: ConversationMemory | None = None,
    long_term_memory: InMemoryStore | None = None,
    db_path: str | None = None,
    llm: Any | None = None,
    system_prompt: str | None = None,
) -> RequestLogAgent:
    """Create an agent from its retriever, MCP client, and optional memory."""
    return RequestLogAgent(
        retriever=retriever,
        mcp_client=mcp_client,
        memory=memory or ConversationMemory(),
        long_term_memory=long_term_memory or LONG_TERM_MEMORY,
        db_path=db_path,
        llm=llm,
        system_prompt=system_prompt,
    )
 
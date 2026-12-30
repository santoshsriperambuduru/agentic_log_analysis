"""Conversation memory and saved solutions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import tiktoken


TOKENIZER = tiktoken.get_encoding("o200k_base")


class InMemoryStore:
    """Store values while the application is running."""

    def __init__(self) -> None:
        self.values_by_key: dict[str, Any] = {}

    def put(self, key: str, value: Any) -> None:
        """Save or replace a value."""
        self.values_by_key[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Read a value."""
        return self.values_by_key.get(key, default)

    def items(self) -> list[tuple[str, Any]]:
        """List saved key/value pairs."""
        return list(self.values_by_key.items())


LONG_TERM_MEMORY = InMemoryStore()


@dataclass
class ConversationMemory:
    """Keep recent messages and compact older ones at a token limit."""

    messages: deque[dict[str, str]] = field(default_factory=deque)
    summary: str = ""
    max_tokens: int = 4000
    summarize_at: int = 2000

    def add(self, role: str, content: str) -> None:
        """Add one user or assistant message."""
        self.messages.append({"role": role, "content": content})

    def get_context(self) -> list[dict[str, str]]:
        """Return a token-limited context, summarizing old messages every 2,000 tokens."""
        messages = list(self.messages)
        if self.max_tokens < 1 or self.summarize_at < 1:
            raise ValueError("Token limits must be positive.")

        if len(messages) > 1 and self.token_estimate(messages) >= self.summarize_at:
            old_messages = messages[:-1]
            snippets = [
                f"{message['role']}: "
                f"{TOKENIZER.decode(TOKENIZER.encode(message['content'])[:32])}"
                for message in old_messages
            ]
            earlier_summary = [self.summary] if self.summary else []
            self.summary = "Earlier conversation: " + " | ".join(
                earlier_summary + snippets
            )
            self.summary = TOKENIZER.decode(
                TOKENIZER.encode(self.summary)[-500:]
            )
            messages = messages[-1:]

        context = messages
        if self.summary:
            context = [{"role": "system", "content": self.summary}] + messages

        while len(context) > 1 and self.token_estimate(context) > self.max_tokens:
            first_message = 1 if context[0]["role"] == "system" else 0
            context.pop(first_message)

        if self.token_estimate(context) > self.max_tokens:
            last_message = context[-1]
            fixed_tokens = self.token_estimate(context[:-1]) if len(context) > 1 else 0
            overhead = 4 if len(context) > 1 else 6
            content_budget = max(0, self.max_tokens - fixed_tokens - overhead)
            last_message["content"] = TOKENIZER.decode(
                TOKENIZER.encode(last_message["content"])[:content_budget]
            )

        self.messages = deque(
            message for message in context
            if message["role"] != "system"
        )
        return context

    @staticmethod
    def token_estimate(messages: list[dict[str, str]]) -> int:
        """Estimate chat tokens using the OpenAI tokenizer and message overhead."""
        return sum(
            len(TOKENIZER.encode(message["content"])) + 4
            for message in messages
        ) + 2

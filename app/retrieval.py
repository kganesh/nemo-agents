"""Retriever contract.

Retrieval is injected through the `Retriever` protocol so a vector store,
search API, or internal knowledge base can be plugged in without touching the
graph. The orchestrator calls it in the `retrieval_guard` node and screens the
result before any agent sees it: retrieved text is third-party data and the
main route for indirect prompt injection.
"""

from __future__ import annotations

from typing import Protocol


class Retriever(Protocol):
    async def aretrieve(self, query: str, k: int = 5) -> list[str]: ...


class NullRetriever:
    async def aretrieve(self, query: str, k: int = 5) -> list[str]:
        return []

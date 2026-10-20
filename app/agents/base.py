"""Agent contract.

An agent is an async callable: AgentState in, partial AgentState update out.
Agents know nothing about guardrails or graph topology; the orchestrator owns
both. That keeps each agent unit-testable with a fake chat model.
"""

from __future__ import annotations

import abc
import asyncio
import logging

from langchain_core.language_models import BaseChatModel

from app.state import AgentState

log = logging.getLogger(__name__)


class Agent(abc.ABC):
    name: str = "agent"

    def __init__(self, llm: BaseChatModel, *, timeout_s: float = 60.0) -> None:
        self._llm = llm
        self._timeout_s = timeout_s

    async def __call__(self, state: AgentState) -> AgentState:
        async with asyncio.timeout(self._timeout_s):
            update = await self.run(state)
        log.info("agent=%s request_id=%s done", self.name, state.get("request_id"))
        return update

    @abc.abstractmethod
    async def run(self, state: AgentState) -> AgentState: ...

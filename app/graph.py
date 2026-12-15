"""LangGraph orchestration with guardrails at every trust boundary.

    START
      -> input_guard ----blocked------------------------------------> END
           |  route=research                route=direct
           v                                     |
         retrieval_guard  (drops flagged chunks, never blocks)
           v                                     |
         research -> research_guard --pass--> synthesizer -> output_guard -> END
            ^              |  fail, attempts < max      ^
            +--------------+                            |
                           fail, attempts == max ------ blocked -> END

Guards are graph nodes, not wrappers around agents, so every rail decision is
an explicit, checkpointed step with an entry in `rail_events`.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents import Agent
from app.guardrails import GuardrailsGateway, Verdict
from app.retrieval import NullRetriever, Retriever
from app.state import AgentState, RailEvent, Route

log = logging.getLogger(__name__)

AGENT_FAILURE_MESSAGE = "Something went wrong while preparing the answer. Please try again."


def _event(stage: str, v: Verdict) -> RailEvent:
    return RailEvent(stage=stage, allowed=v.allowed, blocked_by=v.blocked_by, rails=v.rails, latency_ms=v.latency_ms)


def _blocked(v: Verdict) -> AgentState:
    return {"blocked": True, "blocked_by": v.blocked_by, "final_response": v.content}


class GuardedOrchestrator:
    def __init__(
        self,
        gateway: GuardrailsGateway,
        research: Agent,
        synthesizer: Agent,
        *,
        retriever: Retriever | None = None,
        retrieval_top_k: int = 5,
        max_research_attempts: int = 2,
    ) -> None:
        self._gw = gateway
        self._research = research
        self._synthesizer = synthesizer
        self._retriever = retriever or NullRetriever()
        self._retrieval_top_k = retrieval_top_k
        self._max_research_attempts = max_research_attempts

    # ------------------------------------------------------------ guard nodes
    async def input_guard(self, state: AgentState) -> AgentState:
        v = await self._gw.screen_input(state["query"])
        update: AgentState = {"rail_events": [_event("input", v)]}
        if not v.allowed:
            return update | _blocked(v) | {"route": Route.BLOCKED}
        # Reset per-request fields: with a checkpointer, state persists per thread.
        return update | {
            # Sanitized by the input rails: invisible characters removed.
            "query": v.content,
            "retrieved_chunks": [],
            "route": v.route or Route.RESEARCH,
            "research_attempts": 0,
            "research_feedback": None,
            "blocked": False,
            "blocked_by": None,
        }

    async def retrieval_guard(self, state: AgentState) -> AgentState:
        """Retrieve, then screen every chunk before any agent reads it.

        A flagged chunk is dropped and the request continues: one poisoned
        document must not be able to deny service. Runs once per request, so a
        research retry reuses the already-screened chunks.
        """
        try:
            chunks = await self._retriever.aretrieve(state["query"], k=self._retrieval_top_k)
        except Exception:  # noqa: BLE001 - same containment as an agent failure
            log.exception("retriever failed request_id=%s", state.get("request_id"))
            return {"blocked": True, "blocked_by": "agent_error:retrieval", "final_response": AGENT_FAILURE_MESSAGE}
        if not chunks:
            return {"retrieved_chunks": []}

        v = await self._gw.screen_retrieved(state["query"], chunks)
        if v.dropped:
            log.warning("request_id=%s dropped retrieved chunks: %s", state.get("request_id"), v.dropped)
        event = RailEvent(
            stage="retrieval", allowed=True, blocked_by=None, rails=v.rails, latency_ms=v.latency_ms, dropped=v.dropped
        )
        return {"retrieved_chunks": v.kept, "rail_events": [event]}

    async def research_guard(self, state: AgentState) -> AgentState:
        """Execution rail on the research -> synthesizer hand-off."""
        v = await self._gw.validate_agent_output(state["query"], state.get("research_notes", ""))
        update: AgentState = {"rail_events": [_event("research", v)]}
        if v.allowed:
            return update | {"research_feedback": None}
        if state.get("research_attempts", 0) < self._max_research_attempts:
            log.warning("research rejected by %s; retrying", v.blocked_by)
            return update | {"research_feedback": v.blocked_by}
        return update | _blocked(v)

    async def output_guard(self, state: AgentState) -> AgentState:
        v = await self._gw.screen_output(state["query"], state.get("draft", ""))
        update: AgentState = {"rail_events": [_event("output", v)]}
        if not v.allowed:
            return update | _blocked(v)
        return update | {"final_response": state["draft"], "blocked": False}

    # ------------------------------------------------------------- agent nodes
    def _agent_node(self, agent: Agent) -> Callable[[AgentState], Awaitable[AgentState]]:
        async def node(state: AgentState) -> AgentState:
            try:
                return await agent(state)
            except Exception:  # noqa: BLE001 - one bad model call must not crash the graph
                log.exception("agent=%s request_id=%s failed", agent.name, state.get("request_id"))
                return {"blocked": True, "blocked_by": f"agent_error:{agent.name}", "final_response": AGENT_FAILURE_MESSAGE}

        node.__name__ = agent.name
        return node

    # ----------------------------------------------------------------- routers
    @staticmethod
    def after_input(state: AgentState) -> str:
        if state.get("blocked"):
            return END
        return "retrieval_guard" if state["route"] == Route.RESEARCH else "synthesizer"

    @staticmethod
    def after_retrieval(state: AgentState) -> str:
        return END if state.get("blocked") else "research"

    @staticmethod
    def after_research(state: AgentState) -> str:
        return END if state.get("blocked") else "research_guard"

    @staticmethod
    def after_research_guard(state: AgentState) -> str:
        if state.get("blocked"):
            return END
        return "research" if state.get("research_feedback") else "synthesizer"

    @staticmethod
    def after_synthesizer(state: AgentState) -> str:
        return END if state.get("blocked") else "output_guard"

    # ------------------------------------------------------------------- build
    def compile(self, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
        g = StateGraph(AgentState)

        g.add_node("input_guard", self.input_guard)
        g.add_node("retrieval_guard", self.retrieval_guard)
        g.add_node("research", self._agent_node(self._research))
        g.add_node("research_guard", self.research_guard)
        g.add_node("synthesizer", self._agent_node(self._synthesizer))
        g.add_node("output_guard", self.output_guard)

        g.add_edge(START, "input_guard")
        g.add_conditional_edges("input_guard", self.after_input, ["retrieval_guard", "synthesizer", END])
        g.add_conditional_edges("retrieval_guard", self.after_retrieval, ["research", END])
        g.add_conditional_edges("research", self.after_research, ["research_guard", END])
        g.add_conditional_edges("research_guard", self.after_research_guard, ["research", "synthesizer", END])
        g.add_conditional_edges("synthesizer", self.after_synthesizer, ["output_guard", END])
        g.add_edge("output_guard", END)

        return g.compile(checkpointer=checkpointer)

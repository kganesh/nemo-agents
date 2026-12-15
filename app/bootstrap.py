"""Composition root: the one place that wires settings, models, rails and graph.

Keeping construction here means an HTTP server, a worker, a CLI, and the test
suite all build the identical graph, differing only in injected models.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from app.agents import ResearchAgent, Retriever, SynthesizerAgent
from app.graph import GuardedOrchestrator
from app.guardrails import GuardrailsGateway
from app.llm import build_chat_model
from app.settings import Settings


def build_graph(
    settings: Settings,
    *,
    gateway: GuardrailsGateway | None = None,
    research_llm: BaseChatModel | None = None,
    synthesizer_llm: BaseChatModel | None = None,
    retriever: Retriever | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    gateway = gateway or GuardrailsGateway.from_settings(settings)
    research_llm = research_llm or build_chat_model(settings, settings.research_model, temperature=0.1)
    synthesizer_llm = synthesizer_llm or build_chat_model(settings, settings.synthesizer_model, temperature=0.3)

    orchestrator = GuardedOrchestrator(
        gateway,
        ResearchAgent(research_llm, timeout_s=settings.agent_timeout_s),
        SynthesizerAgent(synthesizer_llm, timeout_s=settings.agent_timeout_s),
        retriever=retriever,
        retrieval_top_k=settings.retrieval_top_k,
        max_research_attempts=settings.max_research_attempts,
    )
    return orchestrator.compile(checkpointer=checkpointer)

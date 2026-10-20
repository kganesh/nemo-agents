"""Shared graph state.

Every node returns a *partial* update; LangGraph merges it into the state.
`rail_events` uses an additive reducer so each guard node appends to an audit
trail instead of overwriting it.
"""

from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, TypedDict


class Route(StrEnum):
    RESEARCH = "research"  # ResearchAgent -> SynthesizerAgent
    DIRECT = "direct"  # SynthesizerAgent only
    BLOCKED = "blocked"


class RailEvent(TypedDict):
    stage: str  # input | research | output
    allowed: bool
    blocked_by: str | None
    rails: list[str]  # rails that ran, in order
    latency_ms: int


class AgentState(TypedDict, total=False):
    # Request
    request_id: str
    query: str

    # Set by the input guard
    route: Route

    # Agent working memory
    research_notes: str
    research_attempts: int
    research_feedback: str | None  # why the last attempt was rejected
    draft: str

    # Outcome
    final_response: str
    blocked: bool
    blocked_by: str | None

    # Audit trail
    rail_events: Annotated[list[RailEvent], operator.add]

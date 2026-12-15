"""NeMo Guardrails as a policy service for the orchestrator.

The graph calls the gateway at four boundaries:

  screen_input()          user      -> graph   (injection, safety, topic, routing)
  screen_retrieved()      retriever -> agent   (indirect injection in documents)
  validate_agent_output() agent     -> agent   (execution rail on hand-offs)
  screen_output()         graph     -> user    (final answer)

Why LLMRails.generate_async with `options.rails` instead of RunnableRails:
RunnableRails wraps one Runnable and either returns its output or a canned
refusal. At graph edges we need a *verdict* to route on (allowed? which rail
fired? what intent?), and we need the agents to stay plain LangChain runnables
that the graph owns. Running only the input or output rails in "check mode"
gives exactly that, with one rails config shared by every boundary.

Failure policy: any exception or timeout inside the rails is treated as
BLOCKED (fail closed). Routing alone fails open, inside the classify_intent
action, because it is not a safety control. At the retrieval boundary "blocked"
means the chunk is dropped, not that the request is refused: the request
continues with the chunks that passed, or with none.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import GenerationResponse

from app.jailbreak import JailbreakClassifier, NimJailbreakClassifier
from app.settings import Settings
from app.state import DroppedChunk, RetrievedChunk, Route

log = logging.getLogger(__name__)

GUARD_UNAVAILABLE = "guardrails_unavailable"
JAILBREAK_RAIL = "check jailbreak"


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    content: str  # the screened text, or the refusal message if blocked
    blocked_by: str | None = None
    route: Route | None = None
    rails: list[str] = field(default_factory=list)
    latency_ms: int = 0


@dataclass(frozen=True)
class RetrievalVerdict:
    kept: list[RetrievedChunk]
    dropped: list[DroppedChunk] = field(default_factory=list)
    rails: list[str] = field(default_factory=list)
    latency_ms: int = 0


class GuardrailsGateway:
    def __init__(
        self,
        rails: LLMRails,
        retrieval_rails: LLMRails,
        *,
        jailbreak_classifier: JailbreakClassifier | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self._rails = rails
        self._retrieval_rails = retrieval_rails
        self._timeout_s = timeout_s
        if jailbreak_classifier is not None:
            self.use_jailbreak_classifier(jailbreak_classifier)

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_settings(cls, settings: Settings) -> GuardrailsGateway:
        config = RailsConfig.from_path(str(settings.guardrails_config_path))
        overrides = settings.guard_base_url_overrides()
        for model in config.models:
            if model.type in overrides:
                model.parameters = {**(model.parameters or {}), "base_url": overrides[model.type]}
                log.info("guard model %s -> %s", model.type, overrides[model.type])
        api_key = settings.nvidia_api_key.get_secret_value() if settings.nvidia_api_key else None
        classifier = NimJailbreakClassifier(
            settings.jailbreak_detect_base_url, settings.jailbreak_detect_path, api_key
        )
        return cls(
            LLMRails(config),
            LLMRails(RailsConfig.from_path(str(settings.retrieval_rails_config_path))),
            jailbreak_classifier=classifier,
            timeout_s=settings.guard_timeout_s,
        )

    @property
    def rails(self) -> LLMRails:
        return self._rails

    @property
    def retrieval_rails(self) -> LLMRails:
        return self._retrieval_rails

    def use_jailbreak_classifier(self, classifier: JailbreakClassifier) -> None:
        """Inject the classifier into both rail sets (also the test seam)."""
        for rails in (self._rails, self._retrieval_rails):
            rails.register_action_param("jailbreak_classifier", classifier)

    # --------------------------------------------------------------- checks
    async def screen_input(self, user_message: str) -> Verdict:
        """Input rails. On success `content` is the sanitized user message
        (invisible characters removed), which is what the agents must use."""
        verdict = await self._run(
            messages=[{"role": "user", "content": user_message}],
            rail_types=["input"],
            fallback_content=user_message,
        )
        return verdict

    async def screen_retrieved(self, query: str, chunks: list[str]) -> RetrievalVerdict:
        """Retrieval rails: per-chunk verdicts. Flagged chunks are dropped.

        Fails closed per chunk: if the rails error or time out, no chunk is
        admitted and the research agent works without retrieved context.
        """
        if not chunks:
            return RetrievalVerdict(kept=[])
        started = time.perf_counter()
        options = {
            "rails": ["input"],
            "output_vars": ["chunk_verdicts"],
            "log": {"activated_rails": True},
        }
        messages = [
            {"role": "context", "content": {"retrieved_chunks": chunks}},
            {"role": "user", "content": query},
        ]
        rails_ran: list[str] = []
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._retrieval_rails.generate_async(messages=messages, options=options)
            verdicts = (response.output_data or {}).get("chunk_verdicts")
            if not isinstance(verdicts, list) or len(verdicts) != len(chunks):
                raise ValueError(f"retrieval rails returned no usable verdicts: {verdicts!r}")
            rails_ran = [r.name for r in (response.log.activated_rails if response.log else [])]
        except Exception:  # noqa: BLE001 - fail closed: admit nothing
            log.exception("retrieval rails failed; dropping all %d chunks", len(chunks))
            verdicts = [GUARD_UNAVAILABLE] * len(chunks)

        kept = [RetrievedChunk(source=i, text=c) for i, (c, v) in enumerate(zip(chunks, verdicts), 1) if v is None]
        dropped = [DroppedChunk(source=i, blocked_by=str(v)) for i, v in enumerate(verdicts, 1) if v is not None]
        return RetrievalVerdict(kept=kept, dropped=dropped, rails=rails_ran, latency_ms=_ms_since(started))

    async def validate_agent_output(self, user_message: str, agent_output: str) -> Verdict:
        """Execution rail for agent-to-agent hand-offs."""
        return await self._run(
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": agent_output},
            ],
            rail_types=["output"],
            fallback_content=agent_output,
        )

    async def screen_output(self, user_message: str, final_answer: str) -> Verdict:
        return await self.validate_agent_output(user_message, final_answer)

    # ------------------------------------------------------------- internals
    async def _run(self, *, messages: list[dict], rail_types: list[str], fallback_content: str) -> Verdict:
        started = time.perf_counter()
        options = {
            "rails": rail_types,
            "output_vars": ["intent", "user_message", "jailbreak_verdict"],
            "log": {"activated_rails": True},
        }
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._rails.generate_async(messages=messages, options=options)
        except Exception:  # noqa: BLE001 - fail closed on any rails failure
            log.exception("guardrails %s check failed; failing closed", rail_types)
            return Verdict(
                allowed=False,
                content="The request could not be safety-checked right now. Please try again shortly.",
                blocked_by=GUARD_UNAVAILABLE,
                latency_ms=_ms_since(started),
            )

        if not isinstance(response, GenerationResponse):  # defensive; options force this type
            raise TypeError(f"expected GenerationResponse, got {type(response).__name__}")

        activated = response.log.activated_rails if response.log else []
        blocked_by = next((r.name for r in activated if r.stop), None)
        content = _last_content(response) or fallback_content
        output_data = response.output_data or {}

        # The jailbreak rail stops both on a detection and when its classifier
        # gave no answer. Record the second case as an outage, not a detection.
        if blocked_by == JAILBREAK_RAIL and output_data.get("jailbreak_verdict") != "jailbreak":
            blocked_by = GUARD_UNAVAILABLE

        route: Route | None = None
        if blocked_by is None and "input" in rail_types:
            intent = output_data.get("intent")
            route = Route(intent) if intent in (Route.RESEARCH, Route.DIRECT) else Route.RESEARCH
            # Input rails may rewrite the message (invisible characters removed).
            content = output_data.get("user_message") or fallback_content

        return Verdict(
            allowed=blocked_by is None,
            content=content,
            blocked_by=blocked_by,
            route=route,
            rails=[r.name for r in activated],
            latency_ms=_ms_since(started),
        )


def _last_content(response: GenerationResponse) -> str:
    if isinstance(response.response, list) and response.response:
        return response.response[-1].get("content", "") or ""
    if isinstance(response.response, str):
        return response.response
    return ""


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)

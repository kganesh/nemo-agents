"""NeMo Guardrails as a policy service for the orchestrator.

The graph calls the gateway at three boundaries:

  screen_input()          user  -> graph   (safety, topic control, routing)
  validate_agent_output() agent -> agent   (execution rail on hand-offs)
  screen_output()         graph -> user    (final answer)

Why LLMRails.generate_async with `options.rails` instead of RunnableRails:
RunnableRails wraps one Runnable and either returns its output or a canned
refusal. At graph edges we need a *verdict* to route on (allowed? which rail
fired? what intent?), and we need the agents to stay plain LangChain runnables
that the graph owns. Running only the input or output rails in "check mode"
gives exactly that, with one rails config shared by every boundary.

Failure policy: any exception or timeout inside the rails is treated as
BLOCKED (fail closed). Routing alone fails open, inside the classify_intent
action, because it is not a safety control.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import GenerationResponse

from app.settings import Settings
from app.state import Route

log = logging.getLogger(__name__)

GUARD_UNAVAILABLE = "guardrails_unavailable"


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    content: str  # the screened text, or the refusal message if blocked
    blocked_by: str | None = None
    route: Route | None = None
    rails: list[str] = field(default_factory=list)
    latency_ms: int = 0


class GuardrailsGateway:
    def __init__(self, rails: LLMRails, *, timeout_s: float = 15.0) -> None:
        self._rails = rails
        self._timeout_s = timeout_s

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_settings(cls, settings: Settings) -> GuardrailsGateway:
        config = RailsConfig.from_path(str(settings.guardrails_config_path))
        overrides = settings.guard_base_url_overrides()
        for model in config.models:
            if model.type in overrides:
                model.parameters = {**(model.parameters or {}), "base_url": overrides[model.type]}
                log.info("guard model %s -> %s", model.type, overrides[model.type])
        return cls(LLMRails(config), timeout_s=settings.guard_timeout_s)

    @property
    def rails(self) -> LLMRails:
        return self._rails

    # --------------------------------------------------------------- checks
    async def screen_input(self, user_message: str) -> Verdict:
        verdict = await self._run(
            messages=[{"role": "user", "content": user_message}],
            rail_types=["input"],
            fallback_content=user_message,
        )
        return verdict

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
            "output_vars": ["intent"],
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

        route: Route | None = None
        if blocked_by is None and "input" in rail_types:
            intent = (response.output_data or {}).get("intent")
            route = Route(intent) if intent in (Route.RESEARCH, Route.DIRECT) else Route.RESEARCH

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

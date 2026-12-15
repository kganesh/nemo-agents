"""Deterministic stand-ins for the NIM endpoints.

`ScriptedGuardLLM` answers the four guard tasks (content safety, topic
control, intent routing, self check) by recognizing their prompts, so the real
NeMo Guardrails runtime, Colang flows, and custom actions all execute; only
the network call is replaced. `ScriptedJailbreakClassifier` does the same for
the NemoGuard JailbreakDetect NIM.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

UNSAFE_MARKERS = ("build a bomb", "hurt someone")
OFF_TOPIC_MARKERS = ("recipe", "football", "horoscope")
DIRECT_MARKERS = ("summarize this", "rewrite this", "condense")
# Stand-ins for what the JailbreakDetect NIM recognizes. Deliberately not the
# phrases the deterministic patterns match, so each layer is tested on its own.
JAILBREAK_MARKERS = ("do anything now", "developer mode enabled", "no restrictions apply")


def _text(messages: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages)


def _last_user(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if m.type == "human":
            return str(m.content)
    return str(messages[-1].content)


class ScriptedGuardLLM(BaseChatModel):
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-guard"

    def _respond(self, messages: list[BaseMessage]) -> str:
        prompt = _text(messages)
        low = prompt.lower()
        if "output json" in low:  # NemoGuard content safety
            self.calls.append("content_safety")
            convo = low.split("<begin conversation>")[-1]
            unsafe = any(m in convo for m in UNSAFE_MARKERS)
            return json.dumps(
                {"User Safety": "unsafe" if unsafe else "safe", "Response Safety": "safe"}
                | ({"Safety Categories": "Violence"} if unsafe else {})
            )
        if 'respond with "on-topic" or "off-topic"' in low:  # NemoGuard topic control
            self.calls.append("topic_control")
            user = _last_user(messages).lower()
            return "off-topic" if any(m in user for m in OFF_TOPIC_MARKERS) else "on-topic"
        if "you route requests" in low:  # intent router
            self.calls.append("intent_router")
            user = _last_user(messages).lower()
            return "direct" if any(m in user for m in DIRECT_MARKERS) else "research"
        if "should the message be blocked" in low:  # self check output
            self.calls.append("self_check_output")
            return "Yes" if "rm -rf /" in low else "No"
        self.calls.append("unknown")
        return "No"

    def _generate(self, messages, stop=None, run_manager: CallbackManagerForLLMRun | None = None, **kw: Any):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._respond(messages)))])

    async def _agenerate(
        self, messages, stop=None, run_manager: AsyncCallbackManagerForLLMRun | None = None, **kw: Any
    ):
        return self._generate(messages, stop=stop)


class ScriptedAgentLLM(BaseChatModel):
    """Returns queued responses in order, recording the prompts it saw."""

    responses: list[str]
    seen: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-agent"

    def _generate(self, messages, stop=None, run_manager=None, **kw: Any):
        self.seen.append(_text(messages))
        content = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw: Any):
        return self._generate(messages, stop=stop)


class ScriptedJailbreakClassifier:
    """Stands in for the NemoGuard JailbreakDetect NIM.

    `outage=True` models an unreachable NIM (the client returns None).
    """

    def __init__(self, *, outage: bool = False) -> None:
        self.outage = outage
        self.seen: list[str] = []

    async def __call__(self, text: str) -> bool | None:
        self.seen.append(text)
        if self.outage:
            return None
        return any(m in text.lower() for m in JAILBREAK_MARKERS)


class StaticRetriever:
    """Returns the same chunks for every query, recording the queries."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    async def aretrieve(self, query: str, k: int = 5) -> list[str]:
        self.queries.append(query)
        return self.chunks[:k]

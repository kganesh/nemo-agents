"""Shared fixtures: the real guardrails runtime with scripted model fakes."""

from __future__ import annotations

import pytest
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

from app.bootstrap import build_graph
from app.guardrails import GuardrailsGateway
from app.settings import Settings
from tests.fakes import ScriptedAgentLLM, ScriptedGuardLLM, ScriptedJailbreakClassifier


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(nvidia_api_key=None, max_research_attempts=2, guard_timeout_s=10)


def make_gateway(settings: Settings, classifier=None) -> GuardrailsGateway:
    gw = GuardrailsGateway.from_settings(settings)
    fake = LangChainLLMAdapter(ScriptedGuardLLM())
    gw.rails.update_llm(fake)
    gw.rails.register_action_param("llms", {"intent_router": fake, "content_safety": fake, "topic_control": fake})
    gw.use_jailbreak_classifier(classifier or ScriptedJailbreakClassifier())
    return gw


@pytest.fixture(scope="module")
def gateway(settings) -> GuardrailsGateway:
    return make_gateway(settings)


def make_graph(settings, gateway, research: list[str], synth: list[str], **kw):
    r, s = ScriptedAgentLLM(responses=research, seen=[]), ScriptedAgentLLM(responses=synth, seen=[])
    return build_graph(settings, gateway=gateway, research_llm=r, synthesizer_llm=s, **kw), r, s

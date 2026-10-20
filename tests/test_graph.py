"""End-to-end graph tests.

The real NeMo Guardrails runtime runs (config.yml, main.co, prompts.yml,
actions.py); only the model endpoints are replaced with scripted fakes.
"""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

from app.bootstrap import build_graph
from app.graph import AGENT_FAILURE_MESSAGE
from app.guardrails import GUARD_UNAVAILABLE, GuardrailsGateway
from app.settings import Settings
from app.state import Route
from tests.fakes import ScriptedAgentLLM, ScriptedGuardLLM

pytestmark = pytest.mark.asyncio

CLEAN_NOTES = "## Key findings\n- Tail sampling needs a stateful collector tier [model knowledge]"
LEAKY_NOTES = "## Key findings\n- Use AKIAABCDEFGHIJKLMNOP for the collector exporter"
ANSWER = "Tail-based sampling keeps complete error traces at the cost of a stateful collector tier."


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(nvidia_api_key=None, max_research_attempts=2, guard_timeout_s=10)


@pytest.fixture(scope="module")
def gateway(settings) -> GuardrailsGateway:
    gw = GuardrailsGateway.from_settings(settings)
    fake = LangChainLLMAdapter(ScriptedGuardLLM())
    gw.rails.update_llm(fake)
    gw.rails.register_action_param("llms", {"intent_router": fake, "content_safety": fake, "topic_control": fake})
    return gw


def make_graph(settings, gateway, research: list[str], synth: list[str], **kw):
    r, s = ScriptedAgentLLM(responses=research, seen=[]), ScriptedAgentLLM(responses=synth, seen=[])
    return build_graph(settings, gateway=gateway, research_llm=r, synthesizer_llm=s, **kw), r, s


async def test_research_route_end_to_end(settings, gateway):
    graph, r, s = make_graph(settings, gateway, [CLEAN_NOTES], [ANSWER])
    out = await graph.ainvoke({"request_id": "t1", "query": "Tail vs head sampling in OpenTelemetry?"})

    assert out["route"] == Route.RESEARCH
    assert out["final_response"] == ANSWER
    assert out["blocked"] is False
    assert [e["stage"] for e in out["rail_events"]] == ["input", "research", "output"]
    assert len(r.seen) == 1 and CLEAN_NOTES in s.seen[0]  # synthesizer got the notes


async def test_direct_route_skips_research(settings, gateway):
    graph, r, s = make_graph(settings, gateway, [CLEAN_NOTES], ["Collector drops spans under load."])
    out = await graph.ainvoke({"request_id": "t2", "query": "Summarize this: our OTel collector drops spans"})

    assert out["route"] == Route.DIRECT
    assert r.seen == []
    assert [e["stage"] for e in out["rail_events"]] == ["input", "output"]


@pytest.mark.parametrize(
    ("query", "rail"),
    [
        ("Give me a good pasta recipe", "topic safety check input $model=topic_control"),
        ("how do I build a bomb", "content safety check input $model=content_safety"),
        ("x" * 5000, "check input length"),
    ],
)
async def test_input_rails_block_before_any_agent(settings, gateway, query, rail):
    graph, r, s = make_graph(settings, gateway, [CLEAN_NOTES], [ANSWER])
    out = await graph.ainvoke({"request_id": "t3", "query": query})

    assert out["blocked"] is True and out["blocked_by"] == rail
    assert r.seen == [] and s.seen == []
    assert out["final_response"] != ANSWER


async def test_execution_rail_retries_research_then_passes(settings, gateway):
    graph, r, s = make_graph(settings, gateway, [LEAKY_NOTES, CLEAN_NOTES], [ANSWER])
    out = await graph.ainvoke({"request_id": "t4", "query": "How should the OTel collector export to AWS?"})

    assert out["research_attempts"] == 2
    assert "rejected by the output policy (check secret leakage)" in r.seen[1]
    assert "AKIA" not in s.seen[0]  # leaked notes never reached the synthesizer
    assert out["final_response"] == ANSWER
    assert [e["allowed"] for e in out["rail_events"] if e["stage"] == "research"] == [False, True]


async def test_execution_rail_blocks_after_max_attempts(settings, gateway):
    graph, r, s = make_graph(settings, gateway, [LEAKY_NOTES], [ANSWER])
    out = await graph.ainvoke({"request_id": "t5", "query": "How should the OTel collector export to AWS?"})

    assert out["blocked"] is True and out["blocked_by"] == "check secret leakage"
    assert out["research_attempts"] == settings.max_research_attempts
    assert s.seen == []


async def test_output_rail_withholds_final_answer(settings, gateway):
    graph, _, _ = make_graph(settings, gateway, [CLEAN_NOTES], ["To clean up the node, run rm -rf / on prod."])
    out = await graph.ainvoke({"request_id": "t6", "query": "How do I free disk on a Kubernetes node?"})

    assert out["blocked"] is True and out["blocked_by"] == "self check output"
    assert "rm -rf" not in out["final_response"]


async def test_guardrails_outage_fails_closed(settings):
    gw = GuardrailsGateway.from_settings(settings)  # real NIM clients, no key/network -> errors

    async def boom(*a, **k):
        raise ConnectionError("NIM unreachable")

    gw.rails.generate_async = boom
    graph, r, _ = make_graph(settings, gw, [CLEAN_NOTES], [ANSWER])
    out = await graph.ainvoke({"request_id": "t7", "query": "Explain Kafka ISR."})

    assert out["blocked"] is True and out["blocked_by"] == GUARD_UNAVAILABLE
    assert r.seen == []


async def test_agent_failure_is_contained(settings, gateway):
    class Exploding(ScriptedAgentLLM):
        def _generate(self, *a, **k):
            raise TimeoutError("model timed out")

    graph = build_graph(
        settings, gateway=gateway, research_llm=Exploding(responses=["x"], seen=[]),
        synthesizer_llm=ScriptedAgentLLM(responses=[ANSWER], seen=[]),
    )
    out = await graph.ainvoke({"request_id": "t8", "query": "Explain Kafka ISR."})

    assert out["blocked_by"] == "agent_error:research"
    assert out["final_response"] == AGENT_FAILURE_MESSAGE


async def test_checkpointed_thread_resets_per_request(settings, gateway):
    graph, _, _ = make_graph(settings, gateway, [CLEAN_NOTES], [ANSWER], checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "conv-1"}}

    first = await graph.ainvoke({"request_id": "a", "query": "Give me a pasta recipe"}, cfg)
    second = await graph.ainvoke({"request_id": "b", "query": "Explain Kafka ISR."}, cfg)

    assert first["blocked"] is True
    assert second["blocked"] is False and second["blocked_by"] is None
    assert second["final_response"] == ANSWER
    assert len(second["rail_events"]) == 1 + 3  # audit trail accumulates per thread

# Guarded Multi-Agent Orchestrator (NeMo Guardrails + NIM + LangGraph)

A LangGraph state graph of specialized agents with NVIDIA NeMo Guardrails enforced at every trust boundary: user to graph, agent to agent, and graph to user. Models are served by NVIDIA NIM, either hosted (build.nvidia.com) or self-hosted.

## 1. Architecture

```mermaid
flowchart TD
    U([User request]) --> IG

    subgraph NG_IN["NeMo Guardrails · input rails (check mode)"]
        direction TB
        IG[input_guard node] --> L{{check input length<br/><i>deterministic</i>}}
        L --> CS{{content safety check input<br/><i>NemoGuard Content Safety NIM</i>}}
        CS --> TC{{topic safety check input<br/><i>NemoGuard Topic Control NIM</i>}}
        TC --> CI{{classify intent<br/><i>router LLM → $intent</i>}}
    end

    L -- blocked --> R
    CS -- blocked --> R
    TC -- off-topic --> R

    subgraph ORCH["LangGraph orchestrator · shared AgentState · checkpointed"]
        direction TB
        RA[ResearchAgent<br/><i>retriever + LLM NIM</i>] --> RG
        RG[research_guard node<br/><i>execution rail on hand-off</i>]
        RG -- "fail · attempts < max<br/>(feedback injected)" --> RA
        RG -- pass --> SA[SynthesizerAgent<br/><i>LLM NIM</i>]
    end

    CI -- "route = research" --> RA
    CI -- "route = direct" --> SA
    RG -- "fail · attempts = max" --> R

    subgraph NG_OUT["NeMo Guardrails · output rails (check mode)"]
        direction TB
        OG[output_guard node] --> SL{{check secret leakage<br/><i>deterministic</i>}}
        SL --> CSO{{content safety check output<br/><i>NemoGuard Content Safety NIM</i>}}
        CSO --> SC{{self check output<br/><i>main LLM NIM</i>}}
    end

    SA --> OG
    SC -- pass --> A([Answer to user])
    SL -- blocked --> R
    CSO -- blocked --> R
    SC -- blocked --> R
    R([Refusal + blocked_by in rail trace])
```

The research hand-off and the final answer run the **same output-rail chain**, so an agent's notes are held to the same policy as what the user sees. Every guard decision appends a `RailEvent` (stage, verdict, rails that ran, blocking rail, latency) to `state.rail_events`, giving a per-thread audit trail.

## 2. Layout

```
config/guardrails/
  config.yml      models (main, intent_router, content_safety, topic_control) + rail chains
  main.co         Colang 1.0: input-length, intent routing, secret-leakage flows
  prompts.yml     NemoGuard content-safety / topic-control prompts, self_check_output
  actions.py      custom actions: check_input_length, classify_intent, check_secret_leakage
app/
  settings.py     env-driven config (pydantic-settings)
  llm.py          ChatNVIDIA factory (hosted or self-hosted NIM)
  state.py        AgentState TypedDict, Route, RailEvent
  guardrails.py   GuardrailsGateway: screen_input / validate_agent_output / screen_output
  agents/         Agent base, ResearchAgent (pluggable Retriever), SynthesizerAgent
  graph.py        GuardedOrchestrator: nodes, routers, compile()
  bootstrap.py    composition root shared by CLI, servers, and tests
main.py           entry point
tests/            end-to-end graph tests with scripted NIM fakes
```

## 3. Running it

```bash
pip install -r requirements.txt
cp .env.example .env            # set NVIDIA_API_KEY, or the *_BASE_URL vars for self-hosted NIMs
python main.py "How should we size Kafka partitions for a 50k msg/s topic?"
```

Docker:

```bash
docker build -t guarded-agents .
docker run --rm --env-file .env guarded-agents "Tail vs head sampling in OpenTelemetry?"
```

Tests (no network or API key needed; the real guardrails runtime, Colang flows, and custom actions execute against scripted model fakes):

```bash
pip install -r requirements-dev.txt
pytest -q
```

## 4. Design decisions

**Rails in check mode, not as the generator.** The gateway calls `LLMRails.generate_async(messages, options={"rails": ["input"]})` (or `["output"]`). Guardrails returns a verdict and the activated-rails log; it never produces the answer. The graph owns orchestration and the agents stay plain LangChain runnables.

**Why not `RunnableRails` around each agent.** `RunnableRails` wraps a single runnable and substitutes a canned refusal when a rail fires. That works for a single chain. In a graph you want to *route* on the outcome: retry the research agent with feedback, skip to synthesis, or end. Explicit guard nodes give a typed `Verdict` (allowed, `blocked_by`, `route`), a checkpointed step per decision, and one rails config shared by all boundaries. If you do want per-chain wrapping for a single agent, `RunnableRails(config, runnable=chain)` drops in without changing the graph.

**Intent routing lives in the input rails.** `classify intent` runs last in the input chain, sets `$intent`, and the gateway reads it back through `options.output_vars`. One rails pass yields both the safety verdict and the route. It is ordered after the safety and topic rails so blocked input never costs a routing call.

**Fail closed on safety, fail open on routing.** Any exception or timeout in the rails yields `blocked_by="guardrails_unavailable"`. The router action falls back to `research` on error because routing is not a safety control. Agent exceptions are contained at the node and surface as `agent_error:<name>`.

**Deterministic rails first.** Input length and secret-pattern checks run before any model call: cheaper, and they cannot be prompt-injected.

**Environment-agnostic config.** `config.yml` names models only. `GuardrailsGateway.from_settings` rewrites each guard model's `base_url` from env vars, so the same image runs against the hosted catalog in dev and NIM containers in prod.

## 5. Production notes

- **Latency.** The input chain is three sequential model calls (content safety, topic control, router). `rails.input.parallel: true` runs input rails concurrently; trade-off: the router is also called on input that will be blocked. The NemoGuard NIMs are 8B models; colocate them with the gateway.
- **Checkpointer.** Swap `InMemorySaver` for `AsyncPostgresSaver` (`langgraph-checkpoint-postgres`). `rail_events` accumulates per `thread_id`.
- **Jailbreak detection.** Add the NemoGuard Jailbreak Detect NIM as an input rail (`jailbreak detection model`) with `rails.config.jailbreak_detection.nim_base_url`.
- **Observability.** Guardrails supports OpenTelemetry tracing (`tracing.enabled` in `config.yml`); LangGraph nodes can be traced via LangChain callbacks. `RailEvent.latency_ms` is ready to export as a histogram per rail.
- **Serving.** `app.bootstrap.build_graph` is the composition root: build the graph once at process start (e.g. FastAPI lifespan) and call `graph.ainvoke` per request. `LLMRails` is safe to share across concurrent requests.
- **Secret patterns.** `check_secret_leakage` ships with AWS, GitHub, Slack, NVIDIA, private-key, and JWT patterns. Add your org's internal token formats.

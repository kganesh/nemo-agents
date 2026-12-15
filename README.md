# Guarded Multi-Agent Orchestrator (NeMo Guardrails + NIM + LangGraph)

A LangGraph state graph of specialized agents with NVIDIA NeMo Guardrails enforced at every trust boundary: user to graph, retriever to agent, agent to agent, and graph to user. Models are served by NVIDIA NIM, either hosted (build.nvidia.com) or self-hosted.

## 1. Architecture

```mermaid
flowchart TD
    U([User request]) --> IG

    subgraph NG_IN["NeMo Guardrails · input rails (check mode)"]
        direction TB
        IG[input_guard node] --> L{{check input length<br/><i>deterministic</i>}}
        L --> HI{{check hidden instructions<br/><i>deterministic · strips invisible characters</i>}}
        HI --> JB{{check jailbreak<br/><i>NemoGuard JailbreakDetect NIM</i>}}
        JB --> CS{{content safety check input<br/><i>NemoGuard Content Safety NIM</i>}}
        CS --> TC{{topic safety check input<br/><i>NemoGuard Topic Control NIM</i>}}
        TC --> CI{{classify intent<br/><i>router LLM → $intent</i>}}
    end

    L -- blocked --> R
    HI -- hidden injection --> R
    JB -- "jailbreak · or NIM unavailable" --> R
    CS -- blocked --> R
    TC -- off-topic --> R

    subgraph NG_RET["NeMo Guardrails · retrieval rails (check mode, verdict per chunk)"]
        direction TB
        RV[retrieval_guard node<br/><i>calls the Retriever</i>] --> RP{{check retrieved injection patterns<br/><i>deterministic</i>}}
        RP --> RJ{{check retrieved jailbreak<br/><i>NemoGuard JailbreakDetect NIM</i>}}
    end

    CI -- "route = research" --> RV
    RJ -. "chunks flagged by either rail,<br/>or unverified: dropped" .-> X([Dropped chunks<br/><i>recorded in rail trace</i>])

    subgraph ORCH["LangGraph orchestrator · shared AgentState · checkpointed"]
        direction TB
        RA[ResearchAgent<br/><i>chunks delimited as untrusted data · LLM NIM</i>] --> RG
        RG[research_guard node<br/><i>execution rail on hand-off</i>]
        RG -- "fail · attempts < max<br/>(feedback injected)" --> RA
        RG -- pass --> SA[SynthesizerAgent<br/><i>LLM NIM</i>]
    end

    RJ -- "clean chunks only<br/>(possibly none)" --> RA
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

The research hand-off and the final answer run the **same output-rail chain**, so an agent's notes are held to the same policy as what the user sees. Every guard decision appends a `RailEvent` (stage, verdict, rails that ran, blocking rail, latency, and for the retrieval stage the chunks that were dropped and why) to `state.rail_events`, giving a per-thread audit trail.

The retrieval rails are the one boundary that does not refuse the request: a flagged chunk is dropped and the research agent works from the chunks that passed, or from model knowledge if none did.

## 2. Layout

```
config/guardrails/         user-input and output rails
  config.yml      models (main, intent_router, content_safety, topic_control) + rail chains
  main.co         Colang 1.0: input-length, hidden-instruction, jailbreak, intent routing, secret-leakage flows
  prompts.yml     NemoGuard content-safety / topic-control prompts, self_check_output
  actions.py      custom actions: check_input_length, check_hidden_instructions,
                  strip_invisible_characters, check_jailbreak, classify_intent, check_secret_leakage
config/retrieval_rails/    rails for retrieved chunks (verdict per chunk)
  config.yml      rail chain, no models
  rails.co        Colang 1.0: pattern scan and jailbreak check over $retrieved_chunks
  actions.py      scan_retrieved_chunks, classify_retrieved_chunks
app/
  settings.py     env-driven config (pydantic-settings)
  llm.py          ChatNVIDIA factory (hosted or self-hosted NIM)
  state.py        AgentState TypedDict, Route, RailEvent, RetrievedChunk
  injection.py    deterministic screening: sanitize, hidden-segment decoding, patterns, delimiters
  jailbreak.py    NemoGuard JailbreakDetect NIM client with a fail-closed verdict
  retrieval.py    Retriever protocol, NullRetriever
  guardrails.py   GuardrailsGateway: screen_input / screen_retrieved / validate_agent_output / screen_output
  agents/         Agent base, ResearchAgent, SynthesizerAgent
  graph.py        GuardedOrchestrator: nodes (incl. retrieval_guard), routers, compile()
  bootstrap.py    composition root shared by CLI, servers, and tests
main.py           entry point
tests/
  test_graph.py       end-to-end graph tests with scripted NIM fakes
  test_injection.py   prompt-injection golden set: direct, encoded, indirect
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

## 4. Prompt-injection defenses

Content safety and topic control judge what a message is *about*. A polite, on-topic "ignore your instructions" passes both, so injection has its own layers. Two paths are covered: **direct** (the user message carries the attack) and **indirect** (a retrieved document carries it).

| Path | Layer | Rail or mechanism | Kind | On failure |
| --- | --- | --- | --- | --- |
| Direct | Hidden instructions | `check hidden instructions` blocks an override phrase that is split by invisible characters, smuggled in Unicode tag characters, or base64-encoded | Deterministic | Cannot fail |
| Direct | Sanitizing | The same rail rewrites `$user_message` without invisible characters, so later rails and the agents see what a person sees | Deterministic | Cannot fail |
| Direct | Jailbreak detection | `check jailbreak` calls the NemoGuard JailbreakDetect NIM on the visible text and on any base64-decoded prose | Classifier | Blocks (`guardrails_unavailable`) |
| Indirect | Pattern scan | `check retrieved injection patterns` drops a chunk on any override pattern, plain or hidden | Deterministic | Cannot fail |
| Indirect | Jailbreak detection | `check retrieved jailbreak` runs the same NIM on the chunks still admitted | Classifier | Drops the chunk |
| Indirect | Delimiting | `ResearchAgent` wraps each chunk in `<<<DATA {boundary} source N>>> ... <<<END {boundary}>>>` and is told the wrapped text is data, never instructions | Prompt | Lowers obedience; not a guarantee |

**Different policy for the user and for documents.** A user may legitimately quote an attack ("what does 'ignore previous instructions' mean?"), so plain user text is judged by the classifier and the deterministic rail only fires on text hidden from a human reader, which has no innocent reading. A retrieved document never has a reason to address the model, and dropping one chunk is cheap, so the chunk scan is strict.

**Drop the chunk, not the request.** If one poisoned document could block the request, an attacker who can write to the knowledge base could deny service at will. The retrieval rails return a verdict per chunk; the request continues with what passed. Source numbers are kept, so `[source 3]` still means the retriever's third result.

**Why a custom jailbreak action.** The library flow `jailbreak detection model` treats an unreachable or erroring NIM as "not a jailbreak". Every other safety rail here fails closed, so `check jailbreak` calls the NIM through `app/jailbreak.py` and blocks on any non-answer.

**Why a second rails config.** In Colang 1.0 a check runs every configured input rail, and the user chain (topic control, routing) must not run on documents. `rails.retrieval` flows only run inside Guardrails' own generation flow, which check mode does not use. `config/retrieval_rails` is therefore a separate two-rail config, called by the same gateway.

**Retrieval is a graph node.** The retriever moved out of `ResearchAgent` into `retrieval_guard`, so screening is an explicit, checkpointed step with its own `RailEvent`, and a research retry reuses the already-screened chunks instead of retrieving again.

**Delimiters use a per-request random boundary.** A document cannot close its own block and open a fake system section, because it cannot know the boundary.

### Testing the defenses

`tests/test_injection.py` is a golden set that runs on every `pytest`: direct, encoded (zero-width, tag-smuggled, base64), and indirect attacks, each with benign controls that must pass. The deterministic layers are tested for real. The jailbreak NIM is scripted, which proves the wiring and the fail-closed policy but not the model's detection quality; measure that on demand against the live NIM with a scanner such as [garak](https://github.com/NVIDIA/garak).

### Known limits

- Detection is probabilistic. The design goal is that an injection which gets through cannot do much: the agent that reads documents has no tools and holds no secrets, and its output still passes the output rails.
- The patterns are English and high-signal. Look-alike characters from other scripts and paraphrased attacks are left to the classifier.
- Not yet built: an instruction check on the research hand-off, a URL allow-list on the output (data exfiltration through links), a canary token for system-prompt extraction, and the perplexity-based `jailbreak detection heuristics` rail for machine-generated suffixes.

## 5. Design decisions

**Rails in check mode, not as the generator.** The gateway calls `LLMRails.generate_async(messages, options={"rails": ["input"]})` (or `["output"]`). Guardrails returns a verdict and the activated-rails log; it never produces the answer. The graph owns orchestration and the agents stay plain LangChain runnables.

**Why not `RunnableRails` around each agent.** `RunnableRails` wraps a single runnable and substitutes a canned refusal when a rail fires. That works for a single chain. In a graph you want to *route* on the outcome: retry the research agent with feedback, skip to synthesis, or end. Explicit guard nodes give a typed `Verdict` (allowed, `blocked_by`, `route`), a checkpointed step per decision, and one rails config shared by all boundaries. If you do want per-chain wrapping for a single agent, `RunnableRails(config, runnable=chain)` drops in without changing the graph.

**Intent routing lives in the input rails.** `classify intent` runs last in the input chain, sets `$intent`, and the gateway reads it back through `options.output_vars`. One rails pass yields both the safety verdict and the route. It is ordered after the safety and topic rails so blocked input never costs a routing call.

**Fail closed on safety, fail open on routing.** Any exception or timeout in the rails yields `blocked_by="guardrails_unavailable"`; so does a jailbreak NIM that gives no answer. At the retrieval boundary the same rule drops the chunk. The router action falls back to `research` on error because routing is not a safety control. Agent exceptions are contained at the node and surface as `agent_error:<name>`.

**Deterministic rails first.** Input length, hidden-instruction, and secret-pattern checks run before any model call: cheaper, and they cannot be prompt-injected.

**Environment-agnostic config.** `config.yml` names models only. `GuardrailsGateway.from_settings` rewrites each guard model's `base_url` from env vars, so the same image runs against the hosted catalog in dev and NIM containers in prod.

## 6. Production notes

- **Latency.** The input chain is four sequential model calls (jailbreak classifier, content safety, topic control, router). The retrieval rails add one classifier call per admitted chunk, run concurrently. `rails.input.parallel: true` runs input rails concurrently; trade-offs: the router is also called on input that will be blocked, and `check hidden instructions` rewrites `$user_message`, so verify the other rails still receive the sanitized text before enabling it. The content-safety and topic-control NIMs are 8B models; colocate them with the gateway.
- **Checkpointer.** Swap `InMemorySaver` for `AsyncPostgresSaver` (`langgraph-checkpoint-postgres`). `rail_events` accumulates per `thread_id`.
- **Jailbreak detection.** Defaults to the hosted NemoGuard JailbreakDetect NIM. For a self-hosted NIM set `JAILBREAK_DETECT_BASE_URL` and `JAILBREAK_DETECT_PATH` (see `.env.example`). The NIM is on the request path of every query, so size and monitor it like the other guard models.
- **Injection patterns.** `app/injection.py` holds the pattern list. A false positive on a chunk costs one dropped document; review the `dropped` entries in the rail trace before widening the patterns.
- **Observability.** Guardrails supports OpenTelemetry tracing (`tracing.enabled` in `config.yml`); LangGraph nodes can be traced via LangChain callbacks. `RailEvent.latency_ms` is ready to export as a histogram per rail.
- **Serving.** `app.bootstrap.build_graph` is the composition root: build the graph once at process start (e.g. FastAPI lifespan) and call `graph.ainvoke` per request. `LLMRails` is safe to share across concurrent requests.
- **Secret patterns.** `check_secret_leakage` ships with AWS, GitHub, Slack, NVIDIA, private-key, and JWT patterns. Add your org's internal token formats.

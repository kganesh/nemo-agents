"""Entry point: build the guarded multi-agent graph and run one query.

    export NVIDIA_API_KEY=nvapi-...
    python main.py "How should we size Kafka partitions for a 50k msg/s topic?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid

from langgraph.checkpoint.memory import InMemorySaver

from app.bootstrap import build_graph
from app.settings import get_settings
from app.state import AgentState

DEFAULT_QUERY = "What are the trade-offs between tail-based and head-based sampling in OpenTelemetry?"


async def run(query: str, *, thread_id: str | None = None, show_trace: bool = True) -> AgentState:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Guardrails is chatty at INFO; keep it to warnings unless debugging rails.
    logging.getLogger("nemoguardrails").setLevel(logging.WARNING)

    # 1. Models + rails + graph. InMemorySaver is for local runs; use
    #    langgraph-checkpoint-postgres (AsyncPostgresSaver) in deployment.
    graph = build_graph(settings, checkpointer=InMemorySaver())

    # 2. Execute. thread_id scopes checkpointed state; one per conversation.
    request_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id or request_id}}
    result: AgentState = await graph.ainvoke({"request_id": request_id, "query": query}, config=config)

    # 3. Report.
    print("\n=== Response ===\n")
    print(result.get("final_response", ""))
    if show_trace:
        print("\n=== Rail trace ===")
        summary = {
            "request_id": request_id,
            "route": result.get("route"),
            "blocked": result.get("blocked"),
            "blocked_by": result.get("blocked_by"),
            "research_attempts": result.get("research_attempts", 0),
            "rail_events": result.get("rail_events", []),
        }
        print(json.dumps(summary, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the guarded multi-agent graph.")
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--thread-id", default=None, help="Reuse to continue a conversation thread.")
    parser.add_argument("--no-trace", action="store_true", help="Print only the response.")
    args = parser.parse_args()
    asyncio.run(run(args.query, thread_id=args.thread_id, show_trace=not args.no_trace))


if __name__ == "__main__":
    main()

"""ResearchAgent: gathers and structures facts for the synthesizer.

The agent does not retrieve. It reads `state["retrieved_chunks"]`, which the
orchestrator's retrieval guard has already screened, and still treats every
chunk as untrusted: each one is wrapped in a per-request random delimiter and
the system prompt tells the model the wrapped text is data, never
instructions. Screening lowers how often an injection reaches the model;
delimiting lowers how often one that got through is obeyed.

With no retrieved context, the agent reasons from the model's own knowledge
and must label it as such.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agents.base import Agent
from app.injection import UNTRUSTED_DATA_RULE, new_boundary, wrap_untrusted
from app.state import AgentState


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a research agent for a platform-engineering team. Produce research "
            "notes, not a final answer. Another agent writes the answer from your notes.\n\n"
            "Format:\n"
            "## Key findings\n- one fact per bullet, tagged [source N] or [model knowledge]\n"
            "## Trade-offs and caveats\n- ...\n"
            "## Open questions\n- what is ambiguous or needs confirmation\n\n"
            "Rules: never include credentials, hostnames, or personal data. "
            "Do not invent sources. Be concise.\n\n"
            "{untrusted_data_rule}",
        ),
        (
            "human",
            "Question:\n{query}\n\nRetrieved context:\n{context}\n\n{feedback}",
        ),
    ]
)


class ResearchAgent(Agent):
    name = "research"

    def __init__(self, llm: BaseChatModel, *, timeout_s: float = 60.0) -> None:
        super().__init__(llm, timeout_s=timeout_s)
        self._chain = _PROMPT | llm | StrOutputParser()

    async def run(self, state: AgentState) -> AgentState:
        query = state["query"]
        boundary = new_boundary()
        context = "\n\n".join(
            wrap_untrusted(c["text"], label=f"source {c['source']}", boundary=boundary)
            for c in state.get("retrieved_chunks", [])
        ) or "(none)"

        feedback = ""
        if state.get("research_feedback"):
            feedback = (
                "Your previous notes were rejected by the output policy "
                f"({state['research_feedback']}). Rewrite them so they comply."
            )

        notes = await self._chain.ainvoke(
            {
                "query": query,
                "context": context,
                "feedback": feedback,
                "untrusted_data_rule": UNTRUSTED_DATA_RULE.format(boundary=boundary),
            }
        )
        return {
            "research_notes": notes.strip(),
            "research_attempts": state.get("research_attempts", 0) + 1,
        }

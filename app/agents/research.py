"""ResearchAgent: gathers and structures facts for the synthesizer.

Retrieval is injected through the `Retriever` protocol so a vector store,
search API, or internal knowledge base can be plugged in without touching the
graph. With no retriever, the agent reasons from the model's own knowledge and
must label it as such.
"""

from __future__ import annotations

from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agents.base import Agent
from app.state import AgentState


class Retriever(Protocol):
    async def aretrieve(self, query: str, k: int = 5) -> list[str]: ...


class NullRetriever:
    async def aretrieve(self, query: str, k: int = 5) -> list[str]:
        return []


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
            "Do not invent sources. Be concise.",
        ),
        (
            "human",
            "Question:\n{query}\n\nRetrieved context:\n{context}\n\n{feedback}",
        ),
    ]
)


class ResearchAgent(Agent):
    name = "research"

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        retriever: Retriever | None = None,
        top_k: int = 5,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(llm, timeout_s=timeout_s)
        self._retriever = retriever or NullRetriever()
        self._top_k = top_k
        self._chain = _PROMPT | llm | StrOutputParser()

    async def run(self, state: AgentState) -> AgentState:
        query = state["query"]
        docs = await self._retriever.aretrieve(query, k=self._top_k)
        context = "\n".join(f"[source {i}] {d}" for i, d in enumerate(docs, 1)) or "(none)"

        feedback = ""
        if state.get("research_feedback"):
            feedback = (
                "Your previous notes were rejected by the output policy "
                f"({state['research_feedback']}). Rewrite them so they comply."
            )

        notes = await self._chain.ainvoke({"query": query, "context": context, "feedback": feedback})
        return {
            "research_notes": notes.strip(),
            "research_attempts": state.get("research_attempts", 0) + 1,
        }

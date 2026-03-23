"""Agent state definition for the LangGraph ReAct agent."""

from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


@dataclass
class RetrievedDocument:
    """A document chunk retrieved from the vector store."""

    chunk_id: str
    parent_chunk_id: str | None
    content: str
    parent_content: str | None = None
    document_id: str = ""
    filename: str = ""
    reference: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    score: float = 0.0


@dataclass
class Citation:
    """A citation linking a piece of the answer to its source."""

    document_id: str
    filename: str
    reference: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    excerpt: str = ""

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "reference": self.reference,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "excerpt": self.excerpt,
        }


class AgentState(TypedDict):
    """State passed through the LangGraph ReAct agent.

    - ``messages``: conversation history using LangGraph's add_messages reducer.
    - ``documents``: retrieved document chunks.
    - ``citations``: sources cited in the response.
    - ``step_count``: number of agent steps (capped at max_steps).
    - ``conversation_id``: optional conversation ID for history.
    """

    messages: Annotated[list, add_messages]
    documents: list[RetrievedDocument]
    citations: list[Citation]
    step_count: int
    conversation_id: str | None

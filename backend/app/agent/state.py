"""Agent state definition for the LangGraph ReAct agent."""

from dataclasses import dataclass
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
    excerpt: str = ""
    open_url: str | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "parent_chunk_id": self.parent_chunk_id,
            "content": self.content,
            "parent_content": self.parent_content,
            "document_id": self.document_id,
            "filename": self.filename,
            "reference": self.reference,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "score": self.score,
            "excerpt": self.excerpt,
            "open_url": self.open_url,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RetrievedDocument":
        return cls(
            chunk_id=data.get("chunk_id", ""),
            parent_chunk_id=data.get("parent_chunk_id"),
            content=data.get("content", ""),
            parent_content=data.get("parent_content"),
            document_id=data.get("document_id", ""),
            filename=data.get("filename", ""),
            reference=data.get("reference"),
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            section=data.get("section"),
            score=float(data.get("score", 0.0)),
            excerpt=data.get("excerpt", ""),
            open_url=data.get("open_url"),
        )

    def to_source_citation(self) -> "SourceCitation":
        return SourceCitation(
            document_id=self.document_id,
            filename=self.filename,
            reference=self.reference,
            page_start=self.page_start,
            page_end=self.page_end,
            section=self.section,
            excerpt=self.excerpt,
            open_url=self.open_url,
        )


@dataclass
class SourceCitation:
    """A citation linking a piece of the answer to its source."""

    document_id: str
    filename: str
    reference: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    excerpt: str = ""
    open_url: str | None = None

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "reference": self.reference,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "excerpt": self.excerpt,
            "open_url": self.open_url,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SourceCitation":
        return cls(
            document_id=data.get("document_id", ""),
            filename=data.get("filename", ""),
            reference=data.get("reference"),
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            section=data.get("section"),
            excerpt=data.get("excerpt", ""),
            open_url=data.get("open_url"),
        )


Citation = SourceCitation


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
    citations: list[SourceCitation]
    step_count: int
    conversation_id: str | None
    final_response: str | None

"""LangGraph ReAct agent graph construction.

Builds the core agent graph:
  User message → Agent (LLM ReAct) ↔ Tools → Citation → Response
"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.guardrails import (
    MAX_STEPS_RESPONSE,
    OFF_TOPIC_RESPONSE,
    check_step_limit,
    is_off_topic,
)
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import AgentState, RetrievedDocument
from app.agent.tools import ALL_TOOLS, parse_retrieval_tool_output
from app.services.citation import append_citations_to_text, dedupe_citations

logger = logging.getLogger(__name__)


def create_agent_graph(llm):
    """Build and compile the LangGraph ReAct agent.

    Args:
        llm: A LangChain chat model (e.g., AzureChatOpenAI) with tools bound.

    Returns:
        A compiled LangGraph StateGraph.
    """
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    tool_node = ToolNode(ALL_TOOLS)

    # ── Node: Agent reasoning ─────────────────────────

    async def agent_node(state: AgentState) -> dict:
        """The main agent reasoning node.

        Receives the current state, adds system prompt if needed,
        and calls the LLM to decide the next action.
        """
        messages = list(state["messages"])

        # Inject system prompt as the first message if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))

        # Check off-topic on the very first user message
        if state["step_count"] == 0:
            user_msg = next(
                (m.content for m in reversed(messages) if hasattr(m, "content") and m.content),
                "",
            )
            if is_off_topic(user_msg):
                return {
                    "messages": [AIMessage(content=OFF_TOPIC_RESPONSE)],
                    "step_count": state["step_count"] + 1,
                }

        # Check step limit
        if check_step_limit(state["step_count"]):
            return {
                "messages": [AIMessage(content=MAX_STEPS_RESPONSE)],
                "step_count": state["step_count"],
            }

        # Call the LLM
        response = await llm_with_tools.ainvoke(messages)

        return {
            "messages": [response],
            "step_count": state["step_count"] + 1,
        }

    def _latest_tool_messages(messages: list) -> list[ToolMessage]:
        tool_messages: list[ToolMessage] = []
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                tool_messages.append(message)
                continue
            break
        return list(reversed(tool_messages))

    def capture_retrieval_context(state: AgentState) -> dict:
        """Capture structured retrieval outputs after a tool execution."""
        documents = list(state.get("documents", []))
        citations = list(state.get("citations", []))
        seen_docs = {doc.chunk_id or f"{doc.document_id}:{doc.page_start}:{doc.section}" for doc in documents}
        existing_citations = dedupe_citations(citations)
        latest_sources = {
            (cite.document_id, cite.page_start, cite.page_end, cite.section)
            for cite in existing_citations
        }

        for tool_message in _latest_tool_messages(state["messages"]):
            payload = parse_retrieval_tool_output(tool_message.content)
            if not payload:
                continue
            for raw_result in payload["results"]:
                document = RetrievedDocument.from_dict(raw_result)
                doc_key = document.chunk_id or f"{document.document_id}:{document.page_start}:{document.section}"
                if doc_key not in seen_docs:
                    documents.append(document)
                    seen_docs.add(doc_key)

                citation = document.to_source_citation()
                cite_key = (
                    citation.document_id,
                    citation.page_start,
                    citation.page_end,
                    citation.section,
                )
                if cite_key not in latest_sources:
                    existing_citations.append(citation)
                    latest_sources.add(cite_key)

        return {
            "documents": documents,
            "citations": existing_citations,
        }

    def finalize_answer(state: AgentState) -> dict:
        """Build the final assistant response with citations appended."""
        final_ai_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None)
            ),
            None,
        )
        raw_text = final_ai_message.content if final_ai_message else ""
        citations = dedupe_citations(state.get("citations", []))
        final_response = append_citations_to_text(raw_text, citations)
        return {
            "final_response": final_response,
            "citations": [citation.to_dict() for citation in citations],
        }

    # ── Routing logic ─────────────────────────────────

    def should_continue(state: AgentState) -> Literal["tools", "finalize"]:
        """Decide whether to call tools or end the conversation."""
        last_message = state["messages"][-1]

        # If LLM made tool calls → execute them
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            if check_step_limit(state["step_count"]):
                return "finalize"
            return "tools"

        return "finalize"

    # ── Build the graph ───────────────────────────────

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("capture_retrieval_context", capture_retrieval_context)
    graph.add_node("finalize_answer", finalize_answer)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "finalize": "finalize_answer"},
    )
    graph.add_edge("tools", "capture_retrieval_context")
    graph.add_edge("capture_retrieval_context", "agent")
    graph.add_edge("finalize_answer", END)

    return graph.compile()

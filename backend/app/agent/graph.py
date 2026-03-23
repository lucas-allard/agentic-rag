"""LangGraph ReAct agent graph construction.

Builds the core agent graph:
  User message → Agent (LLM ReAct) ↔ Tools → Citation → Response
"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.guardrails import (
    MAX_STEPS_RESPONSE,
    OFF_TOPIC_RESPONSE,
    check_step_limit,
    is_off_topic,
)
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import AgentState
from app.agent.tools import ALL_TOOLS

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

    # ── Routing logic ─────────────────────────────────

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        """Decide whether to call tools or end the conversation."""
        last_message = state["messages"][-1]

        # If LLM made tool calls → execute them
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            if check_step_limit(state["step_count"]):
                return "end"
            return "tools"

        # Otherwise → agent is done
        return "end"

    # ── Build the graph ───────────────────────────────

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()

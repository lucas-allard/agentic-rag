"""Chat API endpoints."""

import json
import logging
from typing import AsyncGenerator
import uuid

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import create_agent_graph
from app.agent.state import AgentState
from app.services.azure_openai import get_azure_chat_model
from app.services.citation import append_citations_to_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    """Payload for a chat request."""
    message: str
    conversation_id: str | None = None


# Cache the compiled graph
_agent_graph = None

def get_graph():
    """Get or build the LangGraph agent."""
    global _agent_graph
    if _agent_graph is None:
        llm = get_azure_chat_model(model_type="agent", temperature=0.0)
        _agent_graph = create_agent_graph(llm)
    return _agent_graph


async def stream_agent_events(
    graph,
    message: str,
    conversation_id: str | None = None
) -> AsyncGenerator[str, None]:
    """Stream events from the LangGraph execution to the client via SSE."""
    
    # Initialize state
    state: AgentState = {
        "messages": [HumanMessage(content=message)],
        "documents": [],
        "citations": [],
        "step_count": 0,
        "conversation_id": conversation_id,
    }

    # Configuration for LangGraph (thread_id enables memory persistence if checkpointer added)
    config = {"configurable": {"thread_id": conversation_id or str(uuid.uuid4())}}

    try:
        # We use astream_events to get granular updates (tool calls, token streaming)
        async for event in graph.astream_events(state, config, version="v2"):
            kind = event["event"]
            name = event.get("name", "")

            # 1. Tool execution started
            if kind == "on_tool_start":
                yield json.dumps({
                    "type": "tool_start",
                    "tool": name,
                    "input": event.get("data", {}).get("input"),
                })

            # 2. Tool execution finished
            elif kind == "on_tool_end":
                yield json.dumps({
                    "type": "tool_end",
                    "tool": name,
                })

            # 3. LLM chunk (streaming response text)
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if hasattr(chunk, "content") and chunk.content:
                    # Ignore tool call JSON chunks
                    if not chunk.tool_call_chunks:
                        yield json.dumps({
                            "type": "chunk",
                            "content": chunk.content,
                        })
            
            # 4. Final output from the graph
            elif kind == "on_chain_end" and name == "LangGraph":
                # Only on the outermost graph boundary
                final_state = event["data"]["output"]
                if final_state and "messages" in final_state:
                    last_msg = final_state["messages"][-1]
                    # We might want to append citations here if needed
                    # (Usually handled by LLM or Citation Node, simplified here)
                    yield json.dumps({
                        "type": "done",
                        "conversation_id": config["configurable"]["thread_id"]
                    })
                    
    except Exception as exc:
        logger.exception("Error during agent streaming")
        yield json.dumps({
            "type": "error",
            "message": str(exc),
        })


@router.post("")
async def chat_stream(request: ChatRequest, graph=Depends(get_graph)):
    """Streaming endpoint for the Agentic RAG chat."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    return EventSourceResponse(
        stream_agent_events(graph, request.message, request.conversation_id),
        media_type="text/event-stream"
    )

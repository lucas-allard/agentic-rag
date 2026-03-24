"""Chat API endpoints."""

import json
import logging
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import create_agent_graph
from app.agent.state import AgentState, SourceCitation
from app.database import get_session
from app.models.conversation import Conversation, Message, MessageRole
from app.services.azure_openai import get_azure_chat_model

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    """Payload for a chat request."""
    message: str
    conversation_id: str | None = None


class MessageRead(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    created_at: str
    sources: list[dict] | None = None

    model_config = ConfigDict(from_attributes=True)


class ConversationRead(BaseModel):
    id: uuid.UUID
    title: str | None
    created_at: str

    model_config = ConfigDict(from_attributes=True)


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
    conversation_id: str,
    session: AsyncSession,
    history: list[Message] | None = None
) -> AsyncGenerator[str, None]:
    """Stream events from the LangGraph execution to the client via SSE."""
    user_msg = Message(
        conversation_id=uuid.UUID(conversation_id),
        role=MessageRole.USER,
        content=message
    )
    session.add(user_msg)
    await session.commit()

    # Transformer l'historique en messages LangChain
    langchain_messages = []
    if history:
        for m in history:
            if m.role == MessageRole.USER:
                langchain_messages.append(HumanMessage(content=m.content))
            elif m.role == MessageRole.ASSISTANT:
                langchain_messages.append(AIMessage(content=m.content))
    
    # Ajouter le message actuel à l'historique pour l'agent
    langchain_messages.append(HumanMessage(content=message))

    # Initialize state
    state: AgentState = {
        "messages": langchain_messages,
        "documents": [],
        "citations": [],
        "step_count": 0,
        "conversation_id": conversation_id,
        "final_response": None,
    }

    config = {"configurable": {"thread_id": conversation_id}}
    assistant_content = ""
    final_response = ""
    sources: list[dict] = []

    try:
        async for event in graph.astream_events(state, config, version="v2"):
            kind = event["event"]
            name = event.get("name", "")

            if kind == "on_tool_start":
                yield json.dumps({
                    "type": "tool_start",
                    "tool": name,
                    "input": event.get("data", {}).get("input"),
                })

            elif kind == "on_tool_end":
                yield json.dumps({
                    "type": "tool_end",
                    "tool": name,
                })

            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if hasattr(chunk, "content") and chunk.content:
                    if not chunk.tool_call_chunks:
                        assistant_content += chunk.content
                        yield json.dumps({
                            "type": "chunk",
                            "content": chunk.content,
                        })

            elif kind == "on_chain_end" and name == "finalize_answer":
                output = event.get("data", {}).get("output", {})
                if isinstance(output, dict):
                    final_response = output.get("final_response", "") or assistant_content
                    raw_sources = output.get("citations", []) or output.get("sources", [])
                    if isinstance(raw_sources, list):
                        sources = [
                            SourceCitation.from_dict(source).to_dict()
                            for source in raw_sources
                            if isinstance(source, dict)
                        ]

        if sources:
            yield json.dumps({
                "type": "sources",
                "sources": sources,
            })

        yield json.dumps({
            "type": "done",
            "conversation_id": conversation_id
        })

        final_content = final_response or assistant_content
        if final_content:
            asst_msg = Message(
                conversation_id=uuid.UUID(conversation_id),
                role=MessageRole.ASSISTANT,
                content=final_content,
                metadata_={"sources": sources} if sources else {},
            )
            session.add(asst_msg)
            stmt = select(Conversation).where(Conversation.id == uuid.UUID(conversation_id))
            result = await session.execute(stmt)
            conv = result.scalar_one_or_none()
            if conv and (not conv.title or conv.title in ["Nouvelle conversation", "Reprise de conversation"]):
                conv.title = message[:40] + ("..." if len(message) > 40 else "")
            await session.commit()
    except Exception as exc:
        logger.exception("Error during agent streaming")
        yield json.dumps({
            "type": "error",
            "message": str(exc),
        })


@router.post("")
async def chat_stream(
    request: ChatRequest, 
    graph=Depends(get_graph),
    session: AsyncSession = Depends(get_session)
):
    """Streaming endpoint for the Agentic RAG chat."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    conv_id = request.conversation_id
    history = []
    if not conv_id:
        # Créer une nouvelle conversation
        new_conv = Conversation(title="Nouvelle conversation")
        session.add(new_conv)
        await session.commit()
        await session.refresh(new_conv)
        conv_id = str(new_conv.id)
    else:
        # Vérifier que la conversation existe et charger l'historique
        stmt = select(Conversation).where(Conversation.id == uuid.UUID(conv_id))
        result = await session.execute(stmt)
        if not result.scalar_one_or_none():
            new_conv = Conversation(id=uuid.UUID(conv_id), title="Reprise de conversation")
            session.add(new_conv)
            await session.commit()
        
        # Charger l'historique des messages pour le contexte de l'agent
        msg_stmt = select(Message).where(Message.conversation_id == uuid.UUID(conv_id)).order_by(Message.created_at.asc())
        msg_result = await session.execute(msg_stmt)
        history = list(msg_result.scalars().all())

    return EventSourceResponse(
        stream_agent_events(graph, request.message, conv_id, session, history),
        media_type="text/event-stream"
    )


@router.get("/conversations")
async def list_conversations(session: AsyncSession = Depends(get_session)):
    """List all recent conversations."""
    stmt = select(Conversation).order_by(Conversation.updated_at.desc()).limit(20)
    result = await session.execute(stmt)
    convs = result.scalars().all()
    return [{"id": str(c.id), "title": c.title, "created_at": c.created_at.isoformat()} for c in convs]


@router.get("/conversations/{conversation_id}")
async def get_conversation_history(conversation_id: str, session: AsyncSession = Depends(get_session)):
    """Get all messages for a specific conversation."""
    stmt = select(Message).where(Message.conversation_id == uuid.UUID(conversation_id)).order_by(Message.created_at.asc())
    result = await session.execute(stmt)
    messages = result.scalars().all()
    return [{
        "id": str(m.id), 
        "role": m.role, 
        "content": m.content, 
        "created_at": m.created_at.isoformat(),
        "sources": (m.metadata_ or {}).get("sources"),
    } for m in messages]


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, session: AsyncSession = Depends(get_session)):
    """Delete a conversation and all its messages."""
    stmt = select(Conversation).where(Conversation.id == uuid.UUID(conversation_id))
    result = await session.execute(stmt)
    conv = result.scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
        
    await session.delete(conv) # Cascades to messages
    await session.commit()
    return {"status": "deleted"}

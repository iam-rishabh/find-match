"""Stage 2: Turn budget check — max 4 agent (assistant) turns."""

from fastapi import HTTPException
from app.models import Message

MAX_TURNS = 4


def check(messages: list[Message]) -> None:
    agent_turns = sum(1 for m in messages if m.role == "assistant")
    if agent_turns >= MAX_TURNS:
        raise HTTPException(
            status_code=400,
            detail=f"Conversation limit reached ({MAX_TURNS} turns). Please start a new session.",
        )
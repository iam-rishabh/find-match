"""Stage 4: Intent resolution — decide whether to clarify or proceed to catalogue search."""

from dataclasses import dataclass
from app.pipeline.state_reconstruction import ConversationState


@dataclass
class Intent:
    action: str          # "clarify" | "search" | "end"
    missing_slots: list[str]
    clarifying_question: str = ""


_REQUIRED_SLOTS = ["role", "seniority"]


def resolve(state: ConversationState) -> Intent:
    missing = [s for s in _REQUIRED_SLOTS if not getattr(state, s)]

    if missing:
        questions = {
            "role": "What role are you hiring for?",
            "seniority": "What seniority level is the candidate? (e.g. junior, mid-level, senior)",
        }
        return Intent(
            action="clarify",
            missing_slots=missing,
            clarifying_question=questions[missing[0]],
        )

    return Intent(action="search", missing_slots=[])
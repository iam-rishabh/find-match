"""Orchestrator — wires the 10-stage pipeline.

LLM call is now isolated to stage 10 (reply generation) only.
All retrieval, classification, and ranking is handled by deterministic
rules + the bi-encoder in scoring.py.
"""

import anthropic
from app.models import ChatResponse, Message, Recommendation
from app.pipeline import (
    turn_budget,
    state_reconstruction,
    intent_resolution,
    catalogue_ops,
    scoring,
    gap_check,
    llm_rerank,
)

_client = anthropic.Anthropic()
_REPLY_MODEL = "claude-sonnet-4-20250514"

_SYSTEM = """You are an SHL assessment advisor. Given a job role, seniority, and a list of recommended assessments, write a concise 1-2 sentence reply that:
- Confirms what you understood about the role
- States how many assessments are being returned and why they fit
- Mentions any caveats (e.g. no exact match found)
Be direct. No bullet points. No headers."""


def _build_reply_prompt(state: state_reconstruction.ConversationState, count: int, gap_note: str) -> str:
    role_label = f"{state.seniority} {state.role}".strip()
    prompt = f"Role: {role_label}\nAssessments returned: {count}"
    if gap_note:
        prompt += f"\nCaveat: {gap_note}"
    return prompt


async def run(messages: list[Message]) -> ChatResponse:
    # ── Stage 2: Turn budget ──────────────────────────────────────────────
    turn_budget.check(messages)

    # ── Stage 3: State reconstruction (regex, no LLM) ────────────────────
    state = state_reconstruction.reconstruct(messages)

    # ── Stage 4: Intent resolution (rules, no LLM) ───────────────────────
    intent = intent_resolution.resolve(state)

    if intent.action == "clarify":
        return ChatResponse(
            reply=intent.clarifying_question,
            recommendations=[],
            end_of_conversation=False,
        )

    # ── Stages 5–6: Catalogue filter + keyword search ─────────────────────
    candidates = catalogue_ops.run(state)

    # ── Stage 7: Bi-encoder scoring (no LLM) ─────────────────────────────
    candidates = scoring.score_and_filter(candidates, state)

    # ── Stage 8: Gap check ────────────────────────────────────────────────
    gap = gap_check.check(candidates, state.role)

    # ── Stage 9: Deterministic re-rank + OPQ injection (no LLM) ──────────
    all_text = " ".join(m.content for m in messages)
    final_items = llm_rerank.rerank(
        gap.items,
        user_text=all_text,
        opted_out=llm_rerank.opted_out(all_text),
    )

    # ── Stage 10: LLM reply generation (single, last-step call) ──────────
    prompt = _build_reply_prompt(state, len(final_items), gap.gap_note)
    response = _client.messages.create(
        model=_REPLY_MODEL,
        max_tokens=1000,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    reply = response.content[0].text

    recommendations = [
        Recommendation(name=item.name, url=item.link, test_type=item.test_type)
        for item in final_items
    ]

    agent_turns_after = sum(1 for m in messages if m.role == "assistant") + 1
    end_of_conversation = agent_turns_after >= turn_budget.MAX_TURNS

    return ChatResponse(
        reply=reply,
        recommendations=recommendations,
        end_of_conversation=end_of_conversation,
    )
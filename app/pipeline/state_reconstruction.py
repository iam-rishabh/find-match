"""Stage 3: State reconstruction — deterministic slot extraction, no LLM call.

Extracts: role, seniority, years_experience, languages, duration_max.
Uses regex + keyword maps. Fast, zero-latency, fully testable.
"""

import re
from dataclasses import dataclass, field
from app.models import Message


@dataclass
class ConversationState:
    role: str = ""
    seniority: str = ""
    years_experience: int | None = None
    languages: list[str] = field(default_factory=list)
    job_levels: list[str] = field(default_factory=list)
    duration_max: int | None = None
    raw_history: list[Message] = field(default_factory=list)


# ── Seniority signals ────────────────────────────────────────────────────────
_SENIORITY_MAP: list[tuple[str, str, str]] = [
    ("intern",     "Intern",     "Entry-Level"),
    ("entry",      "Entry-Level","Entry-Level"),
    ("junior",     "Junior",     "Entry-Level"),
    ("graduate",   "Graduate",   "Graduate"),
    ("mid",        "Mid-level",  "Mid-Professional"),
    ("senior",     "Senior",     "Professional Individual Contributor"),
    ("lead",       "Lead",       "Manager"),
    ("staff",      "Staff",      "Professional Individual Contributor"),
    ("principal",  "Principal",  "Manager"),
    ("manager",    "Manager",    "Manager"),
    ("director",   "Director",   "Director"),
    ("vp",         "VP",         "Executive"),
    ("executive",  "Executive",  "Executive"),
    ("c-suite",    "Executive",  "Executive"),
]

_YEARS_TO_SENIORITY: list[tuple[range, str, str]] = [
    (range(0, 2),   "Entry-Level", "Entry-Level"),
    (range(2, 5),   "Mid-level",   "Mid-Professional"),
    (range(5, 9),   "Senior",      "Professional Individual Contributor"),
    (range(9, 100), "Lead",        "Manager"),
]

_ROLE_SUFFIXES = r"(developer|engineer|analyst|manager|designer|architect|scientist|consultant|specialist|lead|head)"


def _extract_years(text: str) -> int | None:
    m = re.search(r"(\d+)\s*(?:\+\s*)?years?", text)
    return int(m.group(1)) if m else None


def _extract_role(text: str) -> str:
    m = re.search(rf"((?:\w+\s){{0,3}}{_ROLE_SUFFIXES})", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _seniority_from_years(years: int) -> tuple[str, str] | None:
    for yr_range, label, level in _YEARS_TO_SENIORITY:
        if years in yr_range:
            return label, level
    return None


def reconstruct(messages: list[Message]) -> ConversationState:
    state = ConversationState(raw_history=messages)
    full_text = " ".join(m.content for m in messages if m.role == "user").lower()

    for kw, label, level in _SENIORITY_MAP:
        if re.search(rf"\b{kw}\b", full_text):
            state.seniority = label
            state.job_levels = [level]
            break

    years = _extract_years(full_text)
    if years is not None:
        state.years_experience = years
        if not state.seniority:
            result = _seniority_from_years(years)
            if result:
                state.seniority, jl = result
                state.job_levels = [jl]

    for m in reversed(messages):
        if m.role == "user":
            role = _extract_role(m.content)
            if role:
                state.role = role
                break

    dm = re.search(r"(?:under|max|within|less than)\s*(\d+)\s*min", full_text)
    if dm:
        state.duration_max = int(dm.group(1))

    return state
"""Stages 5–6: Catalogue filter (job level) + keyword search (role terms)."""

from app.catalogue.loader import CatalogueItem, load
from app.pipeline.state_reconstruction import ConversationState

# Map our internal seniority labels → SHL job_level strings
_LEVEL_MAP: dict[str, list[str]] = {
    "Entry-Level": ["Entry-Level", "General Population", "Graduate"],
    "Mid-level": ["Mid-Professional", "Professional Individual Contributor"],
    "Senior": ["Professional Individual Contributor", "Manager"],
    "Lead": ["Manager", "Front Line Manager", "Supervisor"],
    "Manager": ["Manager", "Director"],
    "Director": ["Director", "Executive"],
    "Executive": ["Executive"],
}


def filter_by_level(items: list[CatalogueItem], state: ConversationState) -> list[CatalogueItem]:
    """Stage 5: hard filter on job level."""
    target_levels = set()
    for label, levels in _LEVEL_MAP.items():
        if label.lower() in state.seniority.lower():
            target_levels.update(levels)

    if not target_levels:
        return items  # no filter if seniority unknown

    return [i for i in items if any(jl in target_levels for jl in i.job_levels)]


def keyword_search(items: list[CatalogueItem], state: ConversationState) -> list[CatalogueItem]:
    """Stage 6: score items by keyword overlap with role/description."""
    role_tokens = set(state.role.lower().split())

    def score(item: CatalogueItem) -> int:
        text = (item.name + " " + item.description).lower()
        return sum(1 for t in role_tokens if t in text)

    scored = sorted(items, key=score, reverse=True)
    return scored


def run(state: ConversationState) -> list[CatalogueItem]:
    catalogue = load()
    filtered = filter_by_level(catalogue, state)
    ranked = keyword_search(filtered, state)
    return ranked
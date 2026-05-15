"""Stage 9: Rule-based re-rank + OPQ default injection.

LLM call removed. Re-ranking is now handled upstream by the bi-encoder (stage 7).
This stage only handles two deterministic responsibilities:
  1. OPQ32r injection — always include unless user opts out.
  2. Parent/report resolution — pair assessments with their report counterparts.

If confidence-based LLM re-ranking is needed in future, add it here behind
a feature flag so it only fires when embed scores are too close to distinguish.
"""

from app.catalogue.loader import CatalogueItem, load

OPQ_NAME = "OPQ32r"
_OPT_OUT_KEYWORDS = ["no personality", "skip opq", "no opq", "no behaviour", "no behavior"]

# Known report pairings: assessment name fragment → report name fragment
_REPORT_PAIRS: dict[str, str] = {
    "Global Skills Assessment": "Global Skills Development Report",
}


def _find_by_name(fragment: str) -> CatalogueItem | None:
    frag = fragment.lower()
    return next((i for i in load() if frag in i.name.lower()), None)


def _inject_opq(items: list[CatalogueItem]) -> list[CatalogueItem]:
    has_opq = any(OPQ_NAME.lower() in i.name.lower() for i in items)
    if not has_opq:
        opq = _find_by_name(OPQ_NAME)
        if opq:
            items = items + [opq]
    return items


def _resolve_reports(items: list[CatalogueItem]) -> list[CatalogueItem]:
    """Append paired report items that aren't already present."""
    names_present = {i.name for i in items}
    extras: list[CatalogueItem] = []
    for assessment_frag, report_frag in _REPORT_PAIRS.items():
        if any(assessment_frag.lower() in i.name.lower() for i in items):
            if report_frag not in names_present:
                report = _find_by_name(report_frag)
                if report:
                    extras.append(report)
    return items + extras


def opted_out(messages_text: str) -> bool:
    text = messages_text.lower()
    return any(kw in text for kw in _OPT_OUT_KEYWORDS)


def rerank(
    items: list[CatalogueItem],
    user_text: str,
    opted_out: bool = False,
) -> list[CatalogueItem]:
    result = list(items)

    if not opted_out:
        result = _inject_opq(result)

    result = _resolve_reports(result)

    return result[:10]
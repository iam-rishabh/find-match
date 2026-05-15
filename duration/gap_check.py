"""Stage 8: Gap check — detect when no strong match exists and surface a proxy."""

from dataclasses import dataclass
from app.catalogue.loader import CatalogueItem


@dataclass
class GapResult:
    items: list[CatalogueItem]
    gap_flagged: bool
    gap_note: str = ""


def check(items: list[CatalogueItem], role: str, top_n: int = 10) -> GapResult:
    role_lower = role.lower()
    exact = [i for i in items if role_lower in i.name.lower() or role_lower in i.description.lower()]

    if not exact:
        return GapResult(
            items=items[:top_n],
            gap_flagged=True,
            gap_note=(
                f"No assessment exactly matches '{role}'. "
                "Showing closest alternatives — consider a general cognitive or personality measure."
            ),
        )

    return GapResult(items=items[:top_n], gap_flagged=False)
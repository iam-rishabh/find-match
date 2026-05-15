"""Catalogue — load and index the SHL product catalogue from JSON."""

import json
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass

CATALOGUE_PATH = Path(__file__).parent / "catalogue.json"


@dataclass
class CatalogueItem:
    entity_id: str
    name: str
    link: str
    job_levels: list[str]
    languages: list[str]
    duration: str
    remote: str
    adaptive: str
    description: str
    keys: list[str]   # test type keys e.g. "Knowledge & Skills"

    @property
    def test_type(self) -> str:
        """Single-letter code derived from keys — used in API response."""
        mapping = {
            "Knowledge & Skills": "K",
            "Personality & Behavior": "P",
            "Ability & Aptitude": "A",
            "Competencies": "C",
            "Development & 360": "D",
            "Biodata & Situational Judgment": "S",
            "Assessment Exercises": "E",
        }
        for k in self.keys:
            if k in mapping:
                return mapping[k]
        return "O"  # Other


@lru_cache(maxsize=1)
def load() -> list[CatalogueItem]:
    if not CATALOGUE_PATH.exists():
        return []
    raw = json.loads(CATALOGUE_PATH.read_text())
    return [
        CatalogueItem(
            entity_id=item["entity_id"],
            name=item["name"],
            link=item["link"],
            job_levels=item.get("job_levels", []),
            languages=item.get("languages", []),
            duration=item.get("duration", ""),
            remote=item.get("remote", ""),
            adaptive=item.get("adaptive", ""),
            description=item.get("description", ""),
            keys=item.get("keys", []),
        )
        for item in raw
        if item.get("status") == "ok"
    ]
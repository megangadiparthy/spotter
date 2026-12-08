"""The exercise library: 880 exercises in an in-memory SQLite database with full-text search.

Data: free-exercise-db (github.com/yuhonas/free-exercise-db), public domain.

Each exercise also gets movement tags (schemas.Tag) from keyword rules, so a
member's limitations ("knee pain", "pregnant, 24 weeks") can become filters
(`exclude_tags`) and checks. The rules are deliberately simple and tested on
examples; they are a screening aid, not clinical judgement.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .schemas import LEVEL_RANK, Equipment, Level, SearchExercisesArgs, Tag

DATA = Path(__file__).parent / "data" / "exercises.json"


def _rx(*words: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(words) + r")\b", re.I)


HIGH_IMPACT = _rx(r"jumps?", r"jumping", r"hops?", r"hopping", r"bounds?", r"bounding", r"burpees?", r"skips?",
                  r"skipping", r"sprints?", r"sprinting", r"jacks?", r"plyo", r"depth jump", r"rope jumping")
KNEE = _rx(r"squats?", r"squatting", r"lunges?", r"lunging", r"split squats?", r"pistol", r"step-?ups?",
           r"leg press", r"sissy", r"hack", r"thrusters?", r"wall sit", r"box jump")
OVERHEAD = _rx(r"overhead", r"military press", r"shoulder press", r"push press", r"jerk", r"snatch",
               r"handstand", r"arnold", r"press behind", r"bradford", r"see-saw press")
SPINE = _rx(r"deadlifts?", r"good mornings?", r"squats?", r"clean", r"snatch", r"jerk", r"rack pull",
            r"zercher", r"thrusters?", r"bent over", r"t-bar", r"atlas", r"yoke", r"stiff-legged", r"romanian")
SUPINE = _rx(r"lying", r"supine", r"bench press", r"floor press", r"crunch(?:es)?", r"sit-?ups?", r"bridges?",
             r"flat", r"decline", r"dead bug", r"flutter kicks?", r"pullover", r"skull ?crushers?", r"leg raises?",
             r"hip thrusts?", r"on back", r"butt lift", r"glute bridge")
TECHNICAL_CATEGORIES = {"olympic weightlifting", "powerlifting", "strongman"}
OVERHEAD_SAFE_PRESSES = _rx(r"bench", r"chest", r"leg", r"floor", r"incline", r"decline", r"calf", r"push-?up",
                            r"press-?up", r"dip")


def tags_for(ex: dict) -> set[Tag]:
    name = ex["name"]
    cat = ex.get("category") or ""
    equip = ex.get("equipment") or "body only"
    primary = set(ex.get("primaryMuscles") or [])
    tags: set[Tag] = set()
    if cat == "plyometrics" or HIGH_IMPACT.search(name):
        tags.add(Tag.high_impact)
    if KNEE.search(name):
        tags.add(Tag.deep_knee_flexion)
    if OVERHEAD.search(name) or ("shoulders" in primary and re.search(r"\bpress", name, re.I)
                                 and not OVERHEAD_SAFE_PRESSES.search(name)):
        tags.add(Tag.overhead)
    if cat in TECHNICAL_CATEGORIES or (equip == "barbell" and SPINE.search(name)) or re.search(
            r"deadlift|good morning", name, re.I):
        tags.add(Tag.spinal_loading)
    if SUPINE.search(name) and not re.search(r"\bside\b", name, re.I):
        tags.add(Tag.supine)
    if cat in TECHNICAL_CATEGORIES or ex.get("level") == "expert":
        tags.add(Tag.technical)
    return tags


@dataclass(frozen=True)
class Exercise:
    id: str
    name: str
    level: Level
    equipment: Equipment
    category: str
    primary: tuple[str, ...]
    secondary: tuple[str, ...]
    tags: frozenset[Tag]
    instructions: tuple[str, ...]

    def card(self) -> dict:
        """What search results show the model: enough to choose, not the full instructions."""
        return {"id": self.id, "name": self.name, "level": self.level.value, "equipment": self.equipment.value,
                "category": self.category, "primary_muscles": list(self.primary),
                "tags": sorted(t.value for t in self.tags)}

    def detail(self) -> dict:
        return {**self.card(), "secondary_muscles": list(self.secondary), "instructions": list(self.instructions)}


class Library:
    def __init__(self, path: Path = DATA):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.by_id: dict[str, Exercise] = {}
        for r in raw:
            ex = Exercise(
                id=r["id"], name=r["name"], level=Level(r["level"]),
                equipment=Equipment(r.get("equipment") or "body only"), category=r.get("category") or "strength",
                primary=tuple(r.get("primaryMuscles") or []), secondary=tuple(r.get("secondaryMuscles") or []),
                tags=frozenset(tags_for(r)), instructions=tuple(r.get("instructions") or []))
            self.by_id[ex.id] = ex
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE fts USING fts5(id UNINDEXED, name, muscles, category, equipment, body)")
        self.db.executemany(
            "INSERT INTO fts VALUES (?,?,?,?,?,?)",
            [(e.id, e.name, " ".join(e.primary + e.secondary), e.category, e.equipment.value,
              " ".join(e.instructions)[:400]) for e in self.by_id.values()])

    def __len__(self) -> int:
        return len(self.by_id)

    def get(self, exercise_id: str) -> Exercise | None:
        return self.by_id.get(exercise_id)

    def search(self, a: SearchExercisesArgs) -> list[Exercise]:
        words = re.findall(r"[a-z0-9]+", a.query.lower())
        rows: list[str]
        if words:
            # any word may match; bm25 ranks; the name column counts most
            q = " OR ".join(f'"{w}"' for w in words)
            rows = [r[0] for r in self.db.execute(
                "SELECT id FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 0, 6.0, 2.0, 1.0, 1.0, 0.5) LIMIT 400", (q,))]
        else:
            rows = sorted(self.by_id)
        equip = {e for e in a.equipment} if a.equipment else None
        muscles = {m.value for m in a.muscles} if a.muscles else None
        out = []
        for rid in rows:
            e = self.by_id[rid]
            if equip is not None and e.equipment not in equip:
                continue
            if muscles is not None and not muscles & set(e.primary):
                continue
            if a.max_level is not None and LEVEL_RANK[e.level] > LEVEL_RANK[a.max_level]:
                continue
            if a.exclude_tags and e.tags & set(a.exclude_tags):
                continue
            if a.category is not None and e.category != a.category:
                continue
            out.append(e)
            if len(out) >= a.limit:
                break
        return out


@lru_cache(maxsize=1)
def library() -> Library:
    return Library()

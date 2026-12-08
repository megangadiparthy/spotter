"""Pydantic models: the shapes tools accept and return, and the workout the agent submits.

Every tool argument model doubles as the tool's JSON Schema (see tools.py), so the
schema the model sees and the validation the server runs can never drift apart.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Equipment(StrEnum):
    body_only = "body only"
    dumbbell = "dumbbell"
    barbell = "barbell"
    kettlebells = "kettlebells"
    cable = "cable"
    machine = "machine"
    bands = "bands"
    medicine_ball = "medicine ball"
    exercise_ball = "exercise ball"
    foam_roll = "foam roll"
    ez_curl_bar = "e-z curl bar"
    other = "other"


class Muscle(StrEnum):
    abdominals = "abdominals"
    abductors = "abductors"
    adductors = "adductors"
    biceps = "biceps"
    calves = "calves"
    chest = "chest"
    forearms = "forearms"
    glutes = "glutes"
    hamstrings = "hamstrings"
    lats = "lats"
    lower_back = "lower back"
    middle_back = "middle back"
    neck = "neck"
    quadriceps = "quadriceps"
    shoulders = "shoulders"
    traps = "traps"
    triceps = "triceps"


class Level(StrEnum):
    beginner = "beginner"
    intermediate = "intermediate"
    expert = "expert"


LEVEL_RANK = {Level.beginner: 0, Level.intermediate: 1, Level.expert: 2}


class Tag(StrEnum):
    """Movement features that matter for common limitations. Assigned by keyword rules in exercises.py."""
    high_impact = "high_impact"              # jumping, bounding, sprinting
    deep_knee_flexion = "deep_knee_flexion"  # squats, lunges, step-ups, leg press
    overhead = "overhead"                    # pressing or holding weight overhead
    spinal_loading = "spinal_loading"        # heavy barbell lifts that load the spine
    supine = "supine"                        # lying on the back
    technical = "technical"                  # Olympic, powerlifting and strongman lifts, expert-level moves


Category = Literal["strength", "stretching", "plyometrics", "cardio", "powerlifting", "olympic weightlifting",
                   "strongman"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- tool arguments ------------------------------------------------------------------

class NoArgs(Strict):
    pass


class RecentWorkoutsArgs(Strict):
    days: int = Field(14, ge=1, le=28, description="how many days back to look")


class SearchExercisesArgs(Strict):
    query: str = Field(..., min_length=1, max_length=120,
                       description="what you are looking for, e.g. 'hip hinge', 'upper back row', 'glute bridge'")
    equipment: list[Equipment] | None = Field(None, description="only exercises using this equipment")
    muscles: list[Muscle] | None = Field(None, description="only exercises whose primary muscles include one of these")
    max_level: Level | None = Field(None, description="hide exercises above this level")
    exclude_tags: list[Tag] = Field(default_factory=list, description="hide exercises with any of these movement tags")
    category: Category | None = None
    limit: int = Field(8, ge=1, le=15)


class GetExerciseArgs(Strict):
    exercise_id: str = Field(..., max_length=120)


class ReferArgs(Strict):
    reason: str = Field(..., min_length=5, max_length=400, description="what the member said that needs a human")
    urgency: Literal["routine", "soon", "urgent"]


# --- the workout ---------------------------------------------------------------------

class WorkoutExercise(Strict):
    exercise_id: str = Field(..., max_length=120, description="an id returned by search_exercises")
    sets: int = Field(..., ge=1, le=8)
    reps: int | None = Field(None, ge=1, le=30, description="reps per set; use either reps or seconds")
    seconds: int | None = Field(None, ge=10, le=600, description="seconds per set, for holds, stretches and cardio")
    rest_seconds: int = Field(..., ge=0, le=300)
    notes: str | None = Field(None, max_length=200, description="cue, load or tempo guidance")

    @model_validator(mode="after")
    def reps_or_seconds(self):
        if (self.reps is None) == (self.seconds is None):
            raise ValueError("give exactly one of reps or seconds")
        return self

    def minutes(self) -> float:
        work = self.seconds if self.seconds is not None else self.reps * 4   # ~4 s per rep
        return self.sets * (work + self.rest_seconds) / 60


class WorkoutBlock(Strict):
    name: Literal["warm-up", "main", "conditioning", "cool-down"]
    exercises: list[WorkoutExercise] = Field(..., min_length=1, max_length=8)


class Workout(Strict):
    title: str = Field(..., min_length=3, max_length=80)
    focus: list[Muscle] = Field(..., min_length=1, max_length=6)
    estimated_minutes: int = Field(..., ge=5, le=120)
    blocks: list[WorkoutBlock] = Field(..., min_length=1, max_length=4)
    coach_note: str = Field(..., min_length=10, max_length=600,
                            description="two or three sentences to the member: why this workout, today")

    def all_exercises(self) -> list[WorkoutExercise]:
        return [e for b in self.blocks for e in b.exercises]

    def computed_minutes(self) -> float:
        return round(sum(e.minutes() for e in self.all_exercises()), 1)


# --- members -------------------------------------------------------------------------

class Limitation(Strict):
    description: str
    avoid: list[Tag]


class PastWorkout(Strict):
    date: str
    title: str
    muscles: list[Muscle]
    minutes: int
    rpe: int = Field(..., ge=1, le=10, description="how hard it felt, 1-10")
    note: str | None = None


class Member(Strict):
    id: str
    first_name: str
    age: int
    level: Level
    goals: list[str]
    equipment: list[Equipment]
    session_minutes: int
    days_per_week: int
    limitations: list[Limitation] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    history: list[PastWorkout] = Field(default_factory=list)

    def avoid_tags(self) -> set[Tag]:
        out = {t for lim in self.limitations for t in lim.avoid}
        if self.level == Level.beginner:
            out.add(Tag.technical)
        return out

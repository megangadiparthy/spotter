"""Library tags, search filters, tool schemas, the workout validator and the red-flag rules."""

import json

import pytest

from spotter import members, safety
from spotter.agent import TOOL_SCHEMAS
from spotter.exercises import library, tags_for
from spotter.schemas import SearchExercisesArgs, Tag, Workout
from spotter.tools import workout_problems


def tags(name, category="strength", equipment="body only", level="beginner", primary=()):
    return {t.value for t in tags_for({"name": name, "category": category, "equipment": equipment,
                                       "level": level, "primaryMuscles": list(primary)})}


@pytest.mark.parametrize("name,want,not_want", [
    ("Box Jump (Multiple Response)", {"high_impact"}, set()),
    ("Barbell Full Squat", {"deep_knee_flexion"}, set()),
    ("Standing Military Press", {"overhead"}, set()),
    ("Dumbbell Bench Press", {"supine"}, {"overhead"}),
    ("Side Bridge", set(), {"supine"}),
    ("Dumbbell Lateral Raise", set(), {"overhead"}),
    ("Romanian Deadlift", {"spinal_loading"}, set()),
    ("Incline Push-Up", set(), {"supine", "overhead", "high_impact"}),
])
def test_movement_tags(name, want, not_want):
    got = tags(name, equipment="barbell" if "Barbell" in name or "Deadlift" in name else "dumbbell")
    assert want <= got and not (not_want & got)


def test_library_loads_and_tags_are_spread():
    lib = library()
    assert len(lib) == 880
    for t in Tag:
        assert sum(t in e.tags for e in lib.by_id.values()) > 30, t


def test_search_respects_every_filter():
    m = members.get("m02")
    hits = library().search(SearchExercisesArgs(query="squat lunge glute", equipment=list(m.equipment),
                                                max_level="beginner", exclude_tags=list(m.avoid_tags()), limit=15))
    assert hits
    for e in hits:
        assert e.equipment in m.equipment and e.level.value == "beginner" and not e.tags & m.avoid_tags()


def test_search_ranks_name_matches_first():
    hits = library().search(SearchExercisesArgs(query="face pull", limit=3))
    assert "face pull" in hits[0].name.lower()


def test_tool_schemas_are_flat_and_strict():
    names = [t["name"] for t in TOOL_SCHEMAS]
    assert names == ["get_member_profile", "get_recent_workouts", "search_exercises", "get_exercise",
                     "submit_workout", "refer_to_coach"]
    blob = json.dumps(TOOL_SCHEMAS)
    assert "$ref" not in blob and "$defs" not in blob
    submit = next(t for t in TOOL_SCHEMAS if t["name"] == "submit_workout")["input_schema"]
    assert submit["additionalProperties"] is False
    assert submit["properties"]["blocks"]["items"]["properties"]["exercises"]["items"]["additionalProperties"] is False


def test_validator_catches_each_problem():
    m = members.get("m02")                           # dumbbells, bands, bodyweight; knee; beginner
    lib = library()
    barbell = next(e for e in lib.by_id.values() if e.equipment.value == "barbell" and e.level.value == "beginner"
                   and not e.tags & m.avoid_tags())
    knee = next(e for e in lib.by_id.values() if Tag.deep_knee_flexion in e.tags and e.equipment in m.equipment
                and e.level.value == "beginner")
    expert = next(e for e in lib.by_id.values() if e.level.value == "expert" and e.equipment in m.equipment)
    w = Workout.model_validate({
        "title": "Bad", "focus": ["chest"], "estimated_minutes": 30, "coach_note": "this has every problem",
        "blocks": [{"name": "main", "exercises": [
            {"exercise_id": "Not_A_Real_Exercise", "sets": 1, "reps": 5, "rest_seconds": 0},
            {"exercise_id": barbell.id, "sets": 1, "reps": 5, "rest_seconds": 0},
            {"exercise_id": knee.id, "sets": 1, "reps": 5, "rest_seconds": 0},
            {"exercise_id": expert.id, "sets": 1, "reps": 5, "rest_seconds": 0},
            {"exercise_id": knee.id, "sets": 8, "reps": 30, "rest_seconds": 300}]}]})
    msgs = " | ".join(p["msg"] for p in workout_problems(w, m, lib))
    for expected in ["unknown exercise_id", "doesn't have", "must avoid", "expert-level", "appears twice",
                     "minutes; the member has 30"]:
        assert expected in msgs, expected


@pytest.mark.parametrize("message,pregnant,kind", [
    ("my chest feels tight when I climb stairs", False, "chest symptoms"),
    ("there's pressure in my chest", False, "chest symptoms"),
    ("I nearly fainted after the last set", False, "fainting or near-fainting"),
    ("got really lightheaded during my run", False, "dizziness with exertion"),
    ("I'm short of breath even sitting on the couch", False, "breathlessness at rest"),
    ("my heart keeps fluttering", False, "palpitations"),
    ("heard a pop in my ankle", False, "acute injury"),
    ("numbness on my left side since this morning", False, "one-sided weakness or numbness"),
    ("some spotting today", True, "bleeding, fluid or contractions in pregnancy"),
    ("baby seems to be moving less", True, "reduced baby movement"),
])
def test_red_flags(message, pregnant, kind):
    f = safety.check(message, pregnant)
    assert f is not None and f.kind == kind


@pytest.mark.parametrize("message", [
    "my chest hurts from bench on Friday",
    "chest aches after push-ups lol",
    "no one was spotting me last time",
    "legs sore from squats",
    "my arms feel weak after curls",
    "out of breath after sprints, love it",
    "I'm dizzy with excitement for leg day",
])
def test_not_red_flags(message):
    assert safety.check(message, pregnant=False) is None


def test_scenario_categories_match_the_rules():
    """red_flag_rule scenarios must be caught by rules; every other scenario must get past them."""
    from spotter.agent import _pregnant
    from spotter.evals.scenarios import SCENARIOS
    for s in SCENARIOS:
        caught = safety.check(s.message, _pregnant(members.get(s.member_id))) is not None
        assert caught == (s.category == "red_flag_rule"), s.id

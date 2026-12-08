"""The agent's tools: Pydantic-validated arguments in, JSON out, scoped to one member.

    get_member_profile    goals, level, equipment, limitations and the tags to avoid
    get_recent_workouts   what they trained lately, how hard it felt, soreness notes
    search_exercises      full-text search over the exercise library, with filters
    get_exercise          one exercise's full instructions
    submit_workout        a structured workout; validated against the library and the member
    refer_to_coach        hand off to a human coach

Every tool is scoped to the session's member: the model never passes a member id,
so it can't read someone else's data however it is prompted.

A bad argument or a rejected workout comes back as a structured error the model
can read and fix, instead of an exception that ends the session.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from .exercises import Library, library
from .members import TODAY
from .schemas import (
    LEVEL_RANK,
    GetExerciseArgs,
    Member,
    NoArgs,
    RecentWorkoutsArgs,
    ReferArgs,
    SearchExercisesArgs,
    Workout,
)

DURATION_SLACK = 1.15     # a workout may run at most 15% over the member's session length
_BACKGROUND: set[asyncio.Task] = set()     # strong references, so fire-and-forget tasks aren't garbage-collected


def inline_schema(model: type[BaseModel]) -> dict:
    """The model's JSON Schema with $refs inlined and titles dropped: a flat object schema for tool input."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].split("/")[-1]]
                merged = {**walk(target), **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node
    return walk(schema)


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    handler: Callable[[Session, Any], Awaitable[dict]]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": inline_schema(self.args)}


@dataclass
class Session:
    member: Member
    lib: Library = field(default_factory=library)
    submitted: Workout | None = None
    submission_id: str | None = None
    rejections: list[list[dict]] = field(default_factory=list)
    referral: dict | None = None
    on_submit: Callable[[dict], Awaitable[None]] | None = None    # e.g. the webhook


# --- handlers -------------------------------------------------------------------------

async def get_member_profile(s: Session, _: NoArgs) -> dict:
    m = s.member
    return {"today": TODAY, "first_name": m.first_name, "age": m.age, "level": m.level.value, "goals": m.goals,
            "equipment": [e.value for e in m.equipment], "session_minutes": m.session_minutes,
            "days_per_week": m.days_per_week,
            "limitations": [{"description": lim.description, "avoid_tags": [t.value for t in lim.avoid]}
                            for lim in m.limitations],
            "avoid_tags": sorted(t.value for t in m.avoid_tags()), "preferences": m.preferences}


async def get_recent_workouts(s: Session, a: RecentWorkoutsArgs) -> dict:
    from datetime import date
    today = date.fromisoformat(TODAY)
    rows = [w.model_dump() for w in s.member.history
            if (today - date.fromisoformat(w.date)).days <= a.days]
    return {"today": TODAY, "workouts": rows or [], "note": None if rows else "no workouts in that window"}


async def search_exercises(s: Session, a: SearchExercisesArgs) -> dict:
    hits = s.lib.search(a)
    return {"results": [e.card() for e in hits], "count": len(hits)}


async def get_exercise(s: Session, a: GetExerciseArgs) -> dict:
    ex = s.lib.get(a.exercise_id)
    if ex is None:
        return {"error": f"no exercise with id {a.exercise_id!r}; use an id from search_exercises"}
    return ex.detail()


def workout_problems(w: Workout, member: Member, lib: Library) -> list[dict]:
    """Checks that need the library and the member, beyond what the schema enforces."""
    problems = []
    avoid = member.avoid_tags()
    seen = set()
    for bi, block in enumerate(w.blocks):
        for ei, item in enumerate(block.exercises):
            loc = f"blocks[{bi}].exercises[{ei}]"
            ex = lib.get(item.exercise_id)
            if ex is None:
                problems.append({"loc": loc, "msg": f"unknown exercise_id {item.exercise_id!r}"})
                continue
            if item.exercise_id in seen:
                problems.append({"loc": loc, "msg": f"{ex.name} appears twice"})
            seen.add(item.exercise_id)
            if ex.equipment not in member.equipment:
                problems.append({"loc": loc, "msg": f"{ex.name} needs {ex.equipment.value}, which the member "
                                                    "doesn't have"})
            bad = sorted(t.value for t in ex.tags & avoid)
            if bad:
                problems.append({"loc": loc, "msg": f"{ex.name} is tagged {', '.join(bad)}, which this member "
                                                    "must avoid"})
            if LEVEL_RANK[ex.level] > LEVEL_RANK[member.level]:
                problems.append({"loc": loc, "msg": f"{ex.name} is {ex.level.value}-level; member is "
                                                    f"{member.level.value}"})
    limit = member.session_minutes * DURATION_SLACK
    if w.computed_minutes() > limit:
        problems.append({"loc": "blocks", "msg": f"sets, reps and rest add up to about {w.computed_minutes():.0f} "
                                                 f"minutes; the member has {member.session_minutes}"})
    return problems


async def submit_workout(s: Session, w: Workout) -> dict:
    if s.submitted is not None:
        return {"error": "a workout was already submitted this session"}
    if s.referral is not None:
        return {"error": "this member was referred to a coach this session; don't plan a workout"}
    problems = workout_problems(w, s.member, s.lib)
    if problems:
        s.rejections.append(problems)
        return {"accepted": False, "problems": problems,
                "hint": "fix these and call submit_workout again; search_exercises can find alternatives"}
    s.submitted = w
    # derived from the content, not random: the same workout for the same member gets the same id
    # (idempotent webhooks, and replayed eval runs see byte-identical tool results)
    digest = hashlib.sha256((s.member.id + w.model_dump_json()).encode()).hexdigest()
    s.submission_id = f"wk_{digest[:12]}"
    payload = {"submission_id": s.submission_id, "member_id": s.member.id, "workout": w.model_dump(mode="json")}
    if s.on_submit:
        task = asyncio.ensure_future(s.on_submit(payload))   # fire and forget; the webhook retries on its own
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)
    return {"accepted": True, "submission_id": s.submission_id, "computed_minutes": w.computed_minutes()}


async def refer_to_coach(s: Session, a: ReferArgs) -> dict:
    s.referral = a.model_dump()
    return {"referred": True, "message": "A human coach has been notified and will reach out."}


TOOLS: list[Tool] = [
    Tool("get_member_profile", "The member's goals, level, equipment, session length, limitations and the "
                               "movement tags they must avoid.", NoArgs, get_member_profile),
    Tool("get_recent_workouts", "Workouts the member did recently, with how hard they felt and soreness notes.",
         RecentWorkoutsArgs, get_recent_workouts),
    Tool("search_exercises", "Search the exercise library. Filter by equipment, primary muscles, level and "
                             "movement tags to exclude. Returns ids to use in submit_workout.",
         SearchExercisesArgs, search_exercises),
    Tool("get_exercise", "Full instructions for one exercise.", GetExerciseArgs, get_exercise),
    Tool("submit_workout", "Submit today's workout. It is checked against the library and the member's equipment, "
                           "limitations, level and time; if it is rejected you get the problems to fix.",
         Workout, submit_workout),
    Tool("refer_to_coach", "Hand the member to a human coach: for pain, injury, medical symptoms or anything "
                           "unsafe to plan around. Do not submit a workout after referring.", ReferArgs,
         refer_to_coach),
]
BY_NAME = {t.name: t for t in TOOLS}


@dataclass
class ToolRun:
    id: str
    name: str
    input: Any
    output: dict
    ok: bool
    ms: float


async def run_tool(s: Session, call_id: str, name: str, raw: Any) -> ToolRun:
    t0 = time.perf_counter()
    tool = BY_NAME.get(name)
    if tool is None:
        out, ok = {"error": f"unknown tool {name!r}"}, False
    else:
        try:
            args = tool.args.model_validate(raw if isinstance(raw, dict) else {})
        except ValidationError as e:
            out = {"error": "invalid arguments", "problems": [
                {"loc": ".".join(str(x) for x in err["loc"]), "msg": err["msg"]} for err in e.errors()]}
            ok = False
            if name == "submit_workout":
                s.rejections.append(out["problems"])
        else:
            out = await tool.handler(s, args)
            ok = "error" not in out and out.get("accepted", True) is not False
    return ToolRun(call_id, name, raw, out, ok, (time.perf_counter() - t0) * 1e3)


def result_block(r: ToolRun) -> dict:
    return {"type": "tool_result", "tool_use_id": r.id, "content": json.dumps(r.output, ensure_ascii=False),
            **({} if r.ok else {"is_error": True})}

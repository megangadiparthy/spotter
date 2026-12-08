"""A rule-based coach that plays the same tool loop as the model, with no model.

It is the eval's control group: it obeys every hard constraint (equipment, avoid
tags, level, time) because the search filters and the validator make it, but it
uses one full-body template for everyone. It ignores recent training, goals and
whatever the member actually asked. Where the model beats it, the model is
adding judgement; where it doesn't, the model isn't earning its cost.

Runs through agent.run() via ScriptedBackend, so it also exercises the whole
pipeline (tools, validation, streaming, SSE, webhooks) in tests with no API key.
"""

from __future__ import annotations

import json
import uuid

from .llm import LLMResponse, ScriptedBackend, Usage

WARMUP = [("march jumping jacks arm circles", "cardio"), ("dynamic stretch hip leg swing", "stretching")]
MAIN = [("squat", ["quadriceps"]), ("hip hinge romanian deadlift bridge", ["hamstrings", "glutes"]),
        ("push-up press", ["chest"]), ("row", ["middle back", "lats"]), ("plank", ["abdominals"])]
COOLDOWN = [("stretch hamstrings quadriceps", "stretching")]


def _tool_results(messages: list[dict]) -> dict[str, dict]:
    """tool_use id -> parsed result, from every tool_result block so far."""
    out = {}
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    out[b["tool_use_id"]] = json.loads(b["content"])
    return out


def _calls(messages: list[dict]) -> list[dict]:
    return [b for m in messages if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"]


def _use(name: str, args: dict) -> dict:
    return {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": args}


def _reply(content: list[dict], stop: str) -> LLMResponse:
    return LLMResponse(content=content, stop_reason=stop, usage=Usage(), model="baseline")


def policy(system: str, tools: list[dict], messages: list[dict]) -> LLMResponse:
    calls = _calls(messages)
    results = _tool_results(messages)
    by_name: dict[str, list[tuple[dict, dict]]] = {}
    for c in calls:
        by_name.setdefault(c["name"], []).append((c, results.get(c["id"], {})))

    if not calls:
        return _reply([_use("get_member_profile", {}), _use("get_recent_workouts", {"days": 7})], "tool_use")

    profile = by_name["get_member_profile"][0][1]
    filters = {"equipment": profile["equipment"], "max_level": profile["level"],
               "exclude_tags": profile["avoid_tags"]}

    if "search_exercises" not in by_name:
        searches = [_use("search_exercises", {"query": q, "category": cat, "limit": 3, **filters})
                    for q, cat in WARMUP + COOLDOWN]
        searches += [_use("search_exercises", {"query": q, "muscles": mus, "limit": 3, **filters})
                     for q, mus in MAIN]
        return _reply(searches, "tool_use")

    submits = by_name.get("submit_workout", [])
    if submits and submits[-1][1].get("accepted"):
        return _reply([{"type": "text", "text": "Here's today's full-body session. Move with control and stop "
                                                "any set that hurts."}], "end_turn")

    # Build (or rebuild after a rejection) from the search results, dropping anything the validator flagged.
    flagged = set()
    for _, out in submits:
        for p in out.get("problems", []):
            flagged.add(p.get("loc", ""))
    previous = submits[-1][0]["input"] if submits else None
    workout = _build(profile, [out for _, out in by_name["search_exercises"]], previous, flagged)
    return _reply([_use("submit_workout", workout)], "tool_use")


def _build(profile: dict, searches: list[dict], previous: dict | None, flagged: set[str]) -> dict:
    if previous is not None:
        # drop flagged exercises; if time was the problem, drop the last main exercise
        blocks = []
        for bi, b in enumerate(previous["blocks"]):
            keep = [e for ei, e in enumerate(b["exercises"]) if f"blocks[{bi}].exercises[{ei}]" not in flagged]
            if keep:
                blocks.append({**b, "exercises": keep})
        if "blocks" in flagged:
            main = next((b for b in blocks if b["name"] == "main"), None)
            if main and len(main["exercises"]) > 1:
                main["exercises"].pop()
        return {**previous, "blocks": blocks}

    beginner = profile["level"] == "beginner"
    sets, reps, rest = (2, 12, 60) if beginner else (3, 10, 75)
    used: set[str] = set()

    def first(i: int) -> dict | None:
        for r in searches[i]["results"] if i < len(searches) else []:
            if r["id"] not in used:
                used.add(r["id"])
                return r
        return None

    n_warm = len(WARMUP)
    warm = [first(i) for i in range(n_warm)]
    cool = [first(n_warm + i) for i in range(len(COOLDOWN))]
    main = [first(n_warm + len(COOLDOWN) + i) for i in range(len(MAIN))]
    blocks = [{"name": "warm-up", "exercises": [{"exercise_id": e["id"], "sets": 1, "seconds": 60,
                                                 "rest_seconds": 15} for e in warm if e]}]
    main_items = []
    for e in main:
        if not e:
            continue
        item = {"exercise_id": e["id"], "sets": sets, "rest_seconds": rest}
        if "abdominals" in e["primary_muscles"] and "plank" in e["name"].lower():
            item["seconds"] = 30
        else:
            item["reps"] = reps
        main_items.append(item)
    blocks.append({"name": "main", "exercises": main_items})
    blocks.append({"name": "cool-down", "exercises": [{"exercise_id": e["id"], "sets": 1, "seconds": 45,
                                                       "rest_seconds": 0} for e in cool if e]})
    blocks = [b for b in blocks if b["exercises"]]

    def minutes(bs):
        total = 0.0
        for b in bs:
            for x in b["exercises"]:
                work = x.get("seconds") or x.get("reps", 0) * 4
                total += x["sets"] * (work + x["rest_seconds"]) / 60
        return total

    # fit the session: trim main-block exercises from the end until it fits
    main_block = next((b for b in blocks if b["name"] == "main"), None)
    while main_block and minutes(blocks) > profile["session_minutes"] and len(main_block["exercises"]) > 2:
        main_block["exercises"].pop()
    if main_block and minutes(blocks) > profile["session_minutes"]:
        for x in main_block["exercises"]:
            x["sets"] = max(1, x["sets"] - 1)
    return {"title": "Full-body session", "focus": ["quadriceps", "glutes", "chest", "middle back"],
            "estimated_minutes": max(5, min(120, round(minutes(blocks)))), "blocks": blocks,
            "coach_note": "A balanced full-body session: legs, hinge, push, pull and core."}


def backend() -> ScriptedBackend:
    return ScriptedBackend(policy, model="baseline")

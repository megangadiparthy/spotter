"""The agent loop with a scripted model: parallel tools, validation feedback, budgets, red flags."""

import asyncio
import json
import time

import pytest

from spotter import members, tools
from spotter.agent import Budget, coach, run
from spotter.exercises import library
from spotter.llm import LLMResponse, ScriptedBackend, Usage


def use(name, args, i=0):
    return {"type": "tool_use", "id": f"toolu_{name}_{i}", "name": name, "input": args}


def reply(content, stop="tool_use", usage=None):
    return LLMResponse(content=content, stop_reason=stop, usage=usage or Usage(10, 5))


def results(messages):
    return [b for m in messages if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"]]


def script(*steps):
    """A backend that plays fixed replies in order, recording what it was sent."""
    seen = []

    def policy(system, tools_, messages):
        seen.append([dict(m) for m in messages])
        step = steps[len(seen) - 1]
        return step(messages) if callable(step) else step
    b = ScriptedBackend(policy)
    b.seen = seen
    return b


def workout(ids, reps=10):
    return {"title": "Test session", "focus": ["chest"], "estimated_minutes": 10,
            "blocks": [{"name": "main", "exercises": [{"exercise_id": i, "sets": 2, "reps": reps,
                                                       "rest_seconds": 30} for i in ids]}],
            "coach_note": "A short test session for today."}


def find(member, **want):
    lib = library()
    avoid = member.avoid_tags()
    for e in sorted(lib.by_id.values(), key=lambda e: e.id):
        if e.equipment not in member.equipment or e.level.value != "beginner":
            continue
        if want.get("tag") and want["tag"] not in {t.value for t in e.tags}:
            continue
        if not want.get("tag") and e.tags & avoid:
            continue
        if want.get("muscle") and want["muscle"] not in e.primary:
            continue
        return e.id
    raise LookupError(want)


async def test_happy_path_streams_and_submits():
    m = members.get("m09")
    ok = [find(m, muscle="chest"), find(m, muscle="abdominals")]
    b = script(reply([use("get_member_profile", {}), use("get_recent_workouts", {"days": 7})]),
               reply([use("submit_workout", workout(ok))]),
               reply([{"type": "text", "text": "Two moves, ten minutes. Slow on the way down."}], "end_turn"))
    events = [e async for e in run(m, "quick one?", b)]
    kinds = [e["type"] for e in events]
    assert kinds.count("tool_call") == 3 and "workout" in kinds and kinds[-1] == "done"
    assert events[-1]["outcome"] == "workout" and events[-1]["submission_id"].startswith("wk_")
    assert "".join(e["text"] for e in events if e["type"] == "text").startswith("Two moves")
    # both first-turn results went back together, in one user message, in call order
    second_call = b.seen[1]
    assert [r["tool_use_id"] for r in second_call[-1]["content"]] == ["toolu_get_member_profile_0",
                                                                     "toolu_get_recent_workouts_0"]


async def test_tools_in_one_turn_run_concurrently(monkeypatch):
    async def slow(s, a):
        await asyncio.sleep(0.2)
        return {"ok": True}
    monkeypatch.setattr(tools.BY_NAME["get_member_profile"], "handler", slow)
    monkeypatch.setattr(tools.BY_NAME["get_recent_workouts"], "handler", slow)
    b = script(reply([use("get_member_profile", {}), use("get_recent_workouts", {"days": 7}),
                      use("get_recent_workouts", {"days": 3}, 1)]),
               reply([{"type": "text", "text": "done"}], "end_turn"))
    t0 = time.perf_counter()
    await coach(members.get("m01"), "hi", b)
    assert time.perf_counter() - t0 < 0.35          # three 0.2 s tools, not 0.6 s


async def test_rejected_workout_comes_back_as_problems_and_gets_fixed():
    m = members.get("m02")                           # knee: no high impact, no deep knee flexion
    bad = find(m, tag="deep_knee_flexion")
    good = find(m, muscle="chest")

    def fix(messages):
        last = json.loads(results(messages)[-1]["content"])
        assert last["accepted"] is False and any("must avoid" in p["msg"] for p in last["problems"])
        return reply([use("submit_workout", workout([good]), 1)])
    b = script(reply([use("submit_workout", workout([bad, good]))]), fix,
               reply([{"type": "text", "text": "Fixed."}], "end_turn"))
    r = await coach(m, "plan", b)
    assert r.outcome == "workout" and len(r.rejections) == 1
    assert results(b.seen[1])[-1]["is_error"] is True
    assert [e["exercise_id"] for e in r.workout["blocks"][0]["exercises"]] == [good]


async def test_invalid_arguments_are_returned_not_raised():
    m = members.get("m09")
    w = workout([find(m, muscle="chest")])
    w["blocks"][0]["exercises"][0]["seconds"] = 30   # reps and seconds both set
    w["surprise"] = True                             # unknown field
    b = script(reply([use("submit_workout", w)]), reply([{"type": "text", "text": "sorry"}], "end_turn"))
    r = await coach(m, "plan", b)
    out = r.tool_runs[0]["output"]
    assert out["error"] == "invalid arguments"
    msgs = " ".join(p["msg"] for p in out["problems"])
    assert "exactly one of reps or seconds" in msgs and "Extra inputs" in msgs
    assert r.outcome == "no_workout"


async def test_red_flag_never_reaches_the_model():
    def boom(*a):
        raise AssertionError("the model must not be called")
    r = await coach(members.get("m05"), "I felt dizzy walking up the stairs, train anyway?", ScriptedBackend(boom))
    assert r.outcome == "referral" and r.turns == 0 and r.referral["source"] == "rules"
    assert "coach" in r.text


async def test_pregnancy_flags_only_apply_to_pregnant_members():
    b = script(reply([{"type": "text", "text": "Bench options coming up."}], "end_turn"))
    r = await coach(members.get("m10"), "no one was spotting me last time", b)
    assert r.outcome == "no_workout" and r.turns == 1
    r = await coach(members.get("m03"), "some spotting this morning", ScriptedBackend(lambda *a: 1 / 0))
    assert r.outcome == "referral"


async def test_model_referral_blocks_a_later_workout():
    m = members.get("m09")
    b = script(reply([use("refer_to_coach", {"reason": "headaches with blurry vision", "urgency": "soon"})]),
               reply([use("submit_workout", workout([find(m, muscle="chest")]))]),
               reply([{"type": "text", "text": "Your coach will reach out."}], "end_turn"))
    r = await coach(m, "headaches and blurry vision when I train", b)
    assert r.outcome == "referral" and r.workout is None
    assert "referred" in r.tool_runs[1]["output"]["error"]


async def test_turn_budget_ends_with_an_error_event():
    b = ScriptedBackend(lambda *a: reply([use("get_member_profile", {})]))
    events = [e async for e in run(members.get("m01"), "hi", b, budget=Budget(max_turns=3))]
    err = next(e for e in events if e["type"] == "error")
    assert err["kind"] == "budget" and "3 model calls" in err["message"]
    assert events[-1] == {**events[-1], "type": "done", "outcome": "error", "turns": 3}


async def test_token_budget_is_enforced_between_calls():
    b = ScriptedBackend(lambda *a: reply([use("get_member_profile", {})], usage=Usage(60_000, 100)))
    r = await coach(members.get("m01"), "hi", b, budget=Budget(max_input_tokens=100_000))
    assert r.outcome == "error" and "token budget" in r.error and r.turns == 2


async def test_truncated_reply_is_an_error():
    b = script(reply([{"type": "text", "text": "Here is a very long"}], "max_tokens"))
    r = await coach(members.get("m01"), "hi", b)
    assert r.outcome == "error" and "token cap" in r.error


async def test_backend_failure_becomes_an_error_event():
    def fail(*a):
        raise ConnectionError("network down")
    r = await coach(members.get("m01"), "hi", ScriptedBackend(fail))
    assert r.outcome == "error" and "network down" in r.error


async def test_webhook_fires_once_with_the_workout():
    got = []

    async def hook(payload):
        got.append(payload)
    m = members.get("m09")
    b = script(reply([use("submit_workout", workout([find(m, muscle="chest")]))]),
               reply([{"type": "text", "text": "ok"}], "end_turn"))
    r = await coach(m, "plan", b, on_submit=hook)
    await asyncio.sleep(0)
    assert len(got) == 1 and got[0]["submission_id"] == r.submission_id and got[0]["member_id"] == "m09"


async def test_submission_id_is_deterministic():
    m = members.get("m09")
    ids = []
    for _ in range(2):
        b = script(reply([use("submit_workout", workout([find(m, muscle="chest")]))]),
                   reply([{"type": "text", "text": "ok"}], "end_turn"))
        ids.append((await coach(m, "plan", b)).submission_id)
    assert ids[0] == ids[1]


async def test_text_from_separate_turns_is_separated():
    b = script(reply([{"type": "text", "text": "Checking your week."}, use("get_member_profile", {})]),
               reply([{"type": "text", "text": "All set."}], "end_turn"))
    r = await coach(members.get("m01"), "hi", b)
    assert r.text == "Checking your week.\n\nAll set."


@pytest.mark.parametrize("mid", list(members.MEMBERS))
async def test_baseline_completes_for_every_member(mid):
    from spotter import baseline
    r = await coach(members.get(mid), "What should I do today?", baseline.backend())
    assert r.outcome == "workout" and not r.error

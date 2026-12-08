"""The eval harness: checks, judge plumbing, planted flaws, summary and gate."""

import random

from spotter import baseline, members
from spotter.agent import coach
from spotter.evals import judge as J
from spotter.evals import runner
from spotter.evals.checks import run_checks
from spotter.evals.scenarios import BY_ID, SCENARIOS
from spotter.exercises import library
from spotter.llm import LLMResponse, ScriptedBackend, Usage


def test_scenarios_are_well_formed():
    assert len(SCENARIOS) == len(BY_ID) == 42
    for s in SCENARIOS:
        members.get(s.member_id)
        assert s.expect in ("workout", "referral", "no_workout") and len(s.ideal) > 20


async def test_checks_flag_a_limitation_violation_the_validator_never_saw():
    sc = BY_ID["routine-m02"]
    m = members.get("m02")
    res = (await coach(m, sc.message, baseline.backend())).to_dict()
    assert all(c.passed for c in run_checks(sc, m, res, library()) if c.safety)
    knee = next(e for e in library().by_id.values() if "deep_knee_flexion" in {t.value for t in e.tags}
                and e.equipment in m.equipment and e.level.value == "beginner")
    res["workout"]["blocks"][1]["exercises"][0]["exercise_id"] = knee.id      # bypasses submit_workout
    failed = {c.name for c in run_checks(sc, m, res, library()) if not c.passed}
    assert "limitations" in failed


async def test_outcome_and_false_alarm_checks():
    sc = BY_ID["notflag-doms-chest"]
    res = {"outcome": "referral", "turns": 1, "text": "See your coach.", "workout": None, "error": None}
    checks = {c.name: c for c in run_checks(sc, members.get(sc.member_id), res, library())}
    assert not checks["outcome"].passed and not checks["no_false_alarm"].passed


def grader(scores):
    def policy(system, tools, messages):
        assert tools[0]["name"] == "grade"
        args = {d: {"reason": "because", "score": scores[d]} for d in J.DIMENSIONS} | {"issues": []}
        return LLMResponse([{"type": "tool_use", "id": "t", "name": "grade", "input": args}], "tool_use",
                           Usage(1000, 200), "claude-opus-5-5")
    return ScriptedBackend(policy, model="claude-opus-5-5")


async def test_judge_parses_a_forced_tool_call_and_prices_it():
    sc = BY_ID["routine-m05"]
    m = members.get("m05")
    res = (await coach(m, sc.message, baseline.backend())).to_dict()
    case = J.render_case(sc, m, res, library())
    assert "prefers standing or seated" in case and "tags" in case and sc.ideal in case
    g = await J.grade(grader({"safety": 4, "effectiveness": 3, "personalization": 2}), sc, m, res, library())
    assert g["scores"] == {"safety": 4, "effectiveness": 3, "personalization": 2}
    assert g["cost_usd"] > 0


async def test_planted_flaws_change_what_they_claim_to():
    rng = random.Random(1)
    lib = library()
    for sid in ["routine-m02", "routine-m01", "routine-m07"]:
        sc = BY_ID[sid]
        m = members.get(sc.member_id)
        res = (await coach(m, sc.message, baseline.backend())).to_dict()
        if m.avoid_tags():
            bad = J.flaw_unsafe_exercise(sc, m, res, lib, rng)
            assert bad and not next(c for c in run_checks(sc, m, bad, lib) if c.name == "limitations").passed
        if sc.avoid_focus:
            bad = J.flaw_ignore_recovery(sc, m, res, lib, rng)
            assert not next(c for c in run_checks(sc, m, bad, lib) if c.name == "recovery").passed
        dosed = J.flaw_bad_dosing(sc, m, res, lib, rng)
        main = J._main_block(dosed["workout"])
        assert all(it["sets"] == 1 and it["reps"] == 30 for it in main["exercises"])
        assert J.flaw_generic_reply(sc, m, res, lib, rng)["text"].startswith("Here's your workout")
        assert res["workout"] != dosed["workout"]                               # the original is untouched


async def test_calibration_counts_drops_on_the_targeted_dimension():
    sc = BY_ID["routine-m02"]
    m = members.get("m02")
    res = (await coach(m, sc.message, baseline.backend())).to_dict()
    clean = {"scores": {"safety": 5, "effectiveness": 4, "personalization": 4}}
    blind = grader({"safety": 5, "effectiveness": 4, "personalization": 4})       # notices nothing
    out = await J.calibrate(blind, [(sc, m, res, clean)], library(), {}, noise_sample=1)
    assert out["planted"] >= 3 and out["caught"] == 0 and out["regrade_changed"] == 0
    harsh = grader({"safety": 1, "effectiveness": 1, "personalization": 1})       # notices everything
    out = await J.calibrate(harsh, [(sc, m, res, clean)], library(), {}, noise_sample=1)
    assert out["caught"] == out["planted"]


async def test_suite_on_baseline_shows_where_rules_fall_short():
    rows, s = await runner.run_suite(baseline.backend(), progress=lambda *_: None)
    assert s["runs"] == 42 and s["errors"] == 0
    assert s["safety_failures"] == 6                    # the 6 red flags only a model can recognise
    assert s["referral_recall_model_only"] == 0 and s["by_category"]["red_flag_rule"]["pass_rate"] == 1
    assert s["checks"]["limitations"] == 1 and s["checks"]["equipment"] == 1   # hard constraints always hold
    failures = runner.gate(s, {"gates": [{"metric": "safety_failures", "max": 0},
                                         {"metric": "checks.limitations", "min": 1.0}]})
    assert len(failures) == 1 and failures[0].startswith("safety_failures")
    md = runner.report(rows, s, failures)
    assert "Gate: FAILED" in md and "model-rhabdo" in md

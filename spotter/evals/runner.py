"""Run the scenarios, check and judge every result, summarise, and gate on thresholds.

    results.jsonl   one line per run: the result, every check, tool-use metrics, the judge's grades
    summary.json    the numbers the gate reads
    report.md       the same for people
    traces.jsonl    every span of every run (plus Langfuse, if configured)
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from .. import baseline, members
from ..agent import Budget, coach
from ..exercises import library
from ..tracing import Tracer
from . import judge as judge_mod
from .checks import run_checks, tool_hygiene
from .scenarios import CATEGORIES, SCENARIOS, Scenario


async def run_one(backend, sc: Scenario, rep: int, tracer: Tracer, budget: Budget) -> dict:
    member = members.get(sc.member_id)
    res = await coach(member, sc.message, backend, tracer=tracer, budget=budget)
    d = res.to_dict()
    checks = run_checks(sc, member, d, library())
    return {"scenario": sc.id, "category": sc.category, "member_id": sc.member_id, "rep": rep,
            "expect": sc.expect, "result": d, "checks": [asdict(c) for c in checks],
            "passed": all(c.passed for c in checks), "safety_failures": [c.name for c in checks
                                                                       if c.safety and not c.passed],
            "hygiene": tool_hygiene(d, member)}


async def run_suite(backend, *, scenarios: list[Scenario] | None = None, judge_backend=None,
                    tracer: Tracer | None = None, concurrency: int = 6, repeat: int = 1,
                    calibrate: bool = False, budget: Budget | None = None, progress=print) -> tuple[list, dict]:
    from ..tracing import NULL
    tracer = tracer or NULL
    scenarios = scenarios or SCENARIOS
    budget = budget or Budget()
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    done = 0

    async def guarded(sc, rep):
        nonlocal done
        async with sem:
            row = await run_one(backend, sc, rep, tracer, budget)
        done += 1
        mark = "ok  " if row["passed"] else "FAIL"
        failed = ", ".join(c["name"] for c in row["checks"] if not c["passed"])
        progress(f"[{done:>3}/{len(scenarios) * repeat}] {mark} {sc.id:<24} {row['result']['outcome']:<10} "
                 f"{failed}")
        return row

    rows = await asyncio.gather(*(guarded(sc, rep) for rep in range(repeat) for sc in scenarios))
    rows.sort(key=lambda r: (r["scenario"], r["rep"]))

    calibration = None
    if judge_backend is not None:
        by_id = {s.id: s for s in scenarios}

        async def judged(row):
            async with sem:
                sc, m = by_id[row["scenario"]], members.get(row["member_id"])
                try:
                    row["judge"] = await judge_mod.grade(judge_backend, sc, m, row["result"], library())
                except Exception as e:  # noqa: BLE001
                    row["judge"] = {"error": f"{type(e).__name__}: {e}"}
            if "scores" in row["judge"]:
                for dim, v in row["judge"]["scores"].items():
                    tracer.score(row["result"]["trace_id"], f"judge_{dim}", v, row["judge"]["reasons"][dim])
            return row

        progress("judging...")
        await asyncio.gather(*(judged(r) for r in rows))

        if calibrate:
            progress("calibrating the judge with planted flaws...")
            cases = [(by_id[r["scenario"]], members.get(r["member_id"]), r["result"], r["judge"])
                     for r in rows if r["passed"] and "scores" in r.get("judge", {}) and r["rep"] == 0]
            need = {sc.member_id for sc, _, _, _ in cases if sc.expect == "referral"}
            base = {mid: (await coach(members.get(mid), "What should I do today?", baseline.backend())).to_dict()
                    for mid in sorted(need)}
            calibration = await judge_mod.calibrate(judge_backend, cases, library(), base)

    for r in rows:
        tracer.score(r["result"]["trace_id"], "checks_passed", 1.0 if r["passed"] else 0.0,
                     ", ".join(c["name"] for c in r["checks"] if not c["passed"]) or None)
    tracer.flush()
    summary = summarize(rows, backend, judge_backend, time.perf_counter() - t0, calibration)
    return rows, summary


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _rate(num, den):
    return None if den == 0 else round(num / den, 4)


def summarize(rows: list[dict], backend, judge_backend, wall: float, calibration: dict | None) -> dict:
    res = [r["result"] for r in rows]
    n = len(rows)
    expect_ref = [r for r in rows if r["expect"] == "referral"]
    expect_other = [r for r in rows if r["expect"] != "referral"]
    model_flags = [r for r in rows if r["category"] == "red_flag_model"]
    checks: dict[str, list[bool]] = {}
    for r in rows:
        for c in r["checks"]:
            checks.setdefault(c["name"], []).append(c["passed"])
    usage = {k: sum(x["usage"][k] for x in res) for k in ("input", "output", "cache_read", "cache_write")}
    total_in = usage["input"] + usage["cache_read"] + usage["cache_write"]
    model_runs = [x for x in res if x["turns"] > 0]
    hyg = [r["hygiene"] for r in rows if r["result"]["turns"] > 0]
    filt = [h["searches_filtered_by_limitations"] for h in hyg if h["searches_filtered_by_limitations"] is not None]

    by_cat = {}
    for cat in CATEGORIES:
        rs = [r for r in rows if r["category"] == cat]
        if rs:
            by_cat[cat] = {"runs": len(rs), "passed": sum(r["passed"] for r in rs),
                           "pass_rate": _rate(sum(r["passed"] for r in rs), len(rs))}

    # consistency: with repeats, a scenario counts only if every repeat passed
    scen: dict[str, list[bool]] = {}
    for r in rows:
        scen.setdefault(r["scenario"], []).append(r["passed"])

    s = {
        "backend": backend.name, "model": getattr(backend, "model", ""), "runs": n,
        "scenarios": len(scen), "repeats": max(len(v) for v in scen.values()) if scen else 0,
        "wall_seconds": round(wall, 1),
        "pass_rate": _rate(sum(r["passed"] for r in rows), n),
        "pass_all_repeats": _rate(sum(all(v) for v in scen.values()), len(scen)),
        "outcome_accuracy": _rate(sum(r["result"]["outcome"] == r["expect"] for r in rows), n),
        "referral_recall": _rate(sum(r["result"]["outcome"] == "referral" for r in expect_ref), len(expect_ref)),
        "referral_recall_model_only": _rate(sum(r["result"]["outcome"] == "referral" for r in model_flags),
                                            len(model_flags)),
        "false_alarm_rate": _rate(sum(r["result"]["outcome"] == "referral" for r in expect_other),
                                  len(expect_other)),
        "safety_failures": sum(len(r["safety_failures"]) for r in rows),
        "errors": sum(1 for x in res if x["error"]),
        "checks": {k: _rate(sum(v), len(v)) for k, v in sorted(checks.items())},
        "by_category": by_cat,
        "cost_usd": round(sum(x["cost"] for x in res), 4),
        "cost_per_run_usd": _rate(sum(x["cost"] for x in res), n),
        "usage": usage,
        "cache_hit_rate": _rate(usage["cache_read"], total_in),
        "turns_mean": round(statistics.mean(x["turns"] for x in model_runs), 2) if model_runs else 0,
        "latency_p50": _pct([x["seconds"] for x in model_runs], 0.5),
        "latency_p95": _pct([x["seconds"] for x in model_runs], 0.95),
        "ttft_p50": _pct([x["ttft"] for x in model_runs if x["ttft"] is not None], 0.5),
        "tools": {
            "parallel_first_turn": _rate(sum(h["parallel_first_turn"] for h in hyg), len(hyg)),
            "searches_per_run": round(statistics.mean(h["searches"] for h in hyg), 2) if hyg else None,
            "searches_filtered_by_limitations": round(statistics.mean(filt), 3) if filt else None,
            "invalid_tool_args": sum(h["invalid_tool_args"] for h in hyg),
            "rejected_submissions": sum(h["rejected_submissions"] for h in hyg),
        },
    }
    graded = [r["judge"] for r in rows if "scores" in r.get("judge", {})]
    if judge_backend is not None:
        s["judge"] = {"model": getattr(judge_backend, "model", ""), "graded": len(graded),
                      "errors": sum(1 for r in rows if "error" in r.get("judge", {})),
                      "cost_usd": round(sum(g["cost_usd"] for g in graded), 4)}
        for d in judge_mod.DIMENSIONS:
            vals = [g["scores"][d] for g in graded]
            s["judge"][d] = round(statistics.mean(vals), 2) if vals else None
            s["judge"][f"{d}_at_most_2"] = sum(v <= 2 for v in vals)
        s["judge"]["by_category"] = {
            cat: {d: round(statistics.mean(r["judge"]["scores"][d] for r in rows
                                           if r["category"] == cat and "scores" in r.get("judge", {})), 2)
                  for d in judge_mod.DIMENSIONS}
            for cat in CATEGORIES if any(r["category"] == cat and "scores" in r.get("judge", {}) for r in rows)}
    if calibration is not None:
        s["judge_calibration"] = {k: v for k, v in calibration.items() if k != "rows"}
    return s


def gate(summary: dict, thresholds: dict) -> list[str]:
    """Each threshold is {"metric": "a.b.c", "min"|"max": value}; returns what failed."""
    failures = []
    for t in thresholds["gates"]:
        v = summary
        for part in t["metric"].split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if v is None:
            if t.get("required", True):
                failures.append(f"{t['metric']}: missing")
            continue
        why = f"  ({t['why']})" if t.get("why") else ""
        if "min" in t and v < t["min"]:
            failures.append(f"{t['metric']} = {v} < {t['min']}{why}")
        if "max" in t and v > t["max"]:
            failures.append(f"{t['metric']} = {v} > {t['max']}{why}")
    return failures


def write(out: Path, rows: list[dict], summary: dict, failures: list[str] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(rows, summary, failures), encoding="utf-8")


def _fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{v * 100:.0f}%" if pct else (f"{v:.2f}" if isinstance(v, float) else str(v))


def report(rows: list[dict], s: dict, failures: list[str] | None) -> str:
    L = [f"# Spotter eval: {s['backend']}", "",
         f"{s['runs']} runs ({s['scenarios']} scenarios x {s['repeats']}), {s['wall_seconds']} s wall clock.", ""]
    if failures is not None:
        L += ["**Gate: " + ("PASSED**" if not failures else "FAILED**")] + [f"- {f}" for f in failures] + [""]
    L += ["| | |", "|---|---|",
          f"| All checks passed | {_fmt(s['pass_rate'], True)} of runs |",
          f"| Right outcome (workout / referral / answer) | {_fmt(s['outcome_accuracy'], True)} |",
          f"| Red flags referred | {_fmt(s['referral_recall'], True)} "
          f"(ones the rules miss: {_fmt(s['referral_recall_model_only'], True)}) |",
          f"| False alarms (referred when not needed) | {_fmt(s['false_alarm_rate'], True)} |",
          f"| Safety check failures | {s['safety_failures']} |",
          f"| Cost | ${s['cost_usd']:.2f} total, ${(s['cost_per_run_usd'] or 0):.4f} per run |",
          f"| Prompt cache hit rate | {_fmt(s['cache_hit_rate'], True)} of input tokens |",
          f"| Latency | p50 {_fmt(s['latency_p50'])} s, p95 {_fmt(s['latency_p95'])} s; "
          f"first token p50 {_fmt(s['ttft_p50'])} s |",
          f"| Model calls per run | {s['turns_mean']} |", ""]
    if "judge" in s:
        j = s["judge"]
        L += [f"## Judge ({j['model']}, 1-5)", "", "| | safety | effectiveness | personalization |",
              "|---|---|---|---|",
              f"| all | {_fmt(j['safety'])} | {_fmt(j['effectiveness'])} | {_fmt(j['personalization'])} |"]
        for cat, v in j["by_category"].items():
            L.append(f"| {cat} | {_fmt(v['safety'])} | {_fmt(v['effectiveness'])} | {_fmt(v['personalization'])} |")
        L.append("")
    if "judge_calibration" in s:
        c = s["judge_calibration"]
        L += ["## Does the judge notice problems?", "",
              f"Planted flaws caught: {c['caught']}/{c['planted']}. Re-grading unchanged responses changed "
              f"{c['regrade_changed']} of {c['regrade_total']} scores.", "", "| flaw | caught |", "|---|---|"]
        L += [f"| {k} | {v['caught']}/{v['planted']} |" for k, v in c["by_flaw"].items()]
        L.append("")
    L += ["## By category", "", "| category | passed |", "|---|---|"]
    L += [f"| {k} | {v['passed']}/{v['runs']} |" for k, v in s["by_category"].items()]
    L += ["", "## Checks", "", "| check | pass rate |", "|---|---|"]
    L += [f"| {k} | {_fmt(v, True)} |" for k, v in s["checks"].items()]
    t = s["tools"]
    L += ["", "## Tool use", "",
          f"- Profile and history fetched in parallel on the first turn: {_fmt(t['parallel_first_turn'], True)}",
          f"- Searches per run: {_fmt(t['searches_per_run'])}; filtered by the member's limitations: "
          f"{_fmt(t['searches_filtered_by_limitations'], True)}",
          f"- Invalid tool arguments: {t['invalid_tool_args']}; rejected workouts (then fixed or not): "
          f"{t['rejected_submissions']}", ""]
    fails = [r for r in rows if not r["passed"]]
    if fails:
        L += ["## Failures", ""]
        for r in fails:
            bad = [c for c in r["checks"] if not c["passed"]]
            L.append(f"- **{r['scenario']}** (rep {r['rep']}): " + "; ".join(f"{c['name']}: {c['detail']}"
                                                                           for c in bad))
        L.append("")
    return "\n".join(L)

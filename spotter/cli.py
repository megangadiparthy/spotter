"""Command line.

    spotter chat m02 "Can I do jump squats today?"      stream one coaching session
    spotter eval --model sonnet --judge opus --calibrate  run the eval suite
    spotter eval --replay                                 re-run from recorded responses: no key, no cost
    spotter serve                                         the SSE API on :8000
    spotter members                                       the demo members
    spotter compare sonnet haiku baseline                 one table across eval runs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from . import baseline, members, tracing
from .agent import Budget, run

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
ROOT = Path(__file__).resolve().parent.parent
CASSETTES = ROOT / "evals" / "cassettes"
DIM, BOLD, GREEN, RED, CYAN, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[31m", "\033[36m", "\033[0m"


def make_backend(name: str, *, record: bool = False, replay: bool = False, caching: bool = True,
                 cassette: str | None = None):
    if name == "baseline":
        return baseline.backend()
    model = MODELS.get(name, name)
    cassette = CASSETTES / f"{cassette or model}{'' if caching else '-nocache'}.jsonl"
    if replay:
        from .llm import ReplayBackend
        return ReplayBackend(cassette, model)
    from .llm import AnthropicBackend, RecordingBackend
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Use --model baseline, or --replay to use recorded responses.")
    b = AnthropicBackend(model=model, caching=caching)
    if record:
        cassette.unlink(missing_ok=True)
        return RecordingBackend(b, cassette)
    return b


async def chat(args) -> None:
    member = members.get(args.member)
    backend = make_backend(args.model)
    tracer = tracing.from_env(ROOT / "runs" / "chat-traces.jsonl")
    print(f"{DIM}{member.first_name} ({member.id}) | {backend.name}{RESET}\n")
    async for e in run(member, args.message, backend, tracer=tracer, budget=Budget()):
        t = e["type"]
        if t == "text":
            print(e["text"], end="", flush=True)
        elif t == "tool_call":
            print(f"\n{CYAN}-> {e['name']}({json.dumps(e['input'], ensure_ascii=False)[:160]}){RESET}")
        elif t == "tool_result":
            out = e["output"]
            if e["name"] == "search_exercises":
                brief = ", ".join(r["name"] for r in out.get("results", []))[:160]
            elif e["name"] == "submit_workout" and not e["ok"]:
                brief = "; ".join(p["msg"] for p in out.get("problems", []))[:300]
            else:
                brief = json.dumps(out, ensure_ascii=False)[:160]
            print(f"{(GREEN if e['ok'] else RED)}<- {e['name']} {e['ms']:.0f} ms: {brief}{RESET}")
        elif t == "workout":
            from .exercises import library
            w = e["workout"]
            print(f"\n{BOLD}{w['title']}{RESET}  ({e['computed_minutes']:.0f} min, {e['submission_id']})")
            for b in w["blocks"]:
                print(f"  {b['name']}")
                for it in b["exercises"]:
                    dose = f"{it['sets']} x {it['reps']}" if it.get("reps") else f"{it['sets']} x {it['seconds']}s"
                    print(f"    {library().get(it['exercise_id']).name:<36} {dose:<9} rest {it['rest_seconds']}s"
                          + (f"  {DIM}{it['notes']}{RESET}" if it.get("notes") else ""))
            print()
        elif t == "referral":
            print(f"{RED}{BOLD}Referred to coach ({e['urgency']}): {e['reason']}{RESET}")
        elif t == "usage":
            u = e["usage"]
            print(f"\n{DIM}[call {e['turn']}: {u['input']} in + {u['cache_read']} cached + {u['cache_write']} "
                  f"cache-write, {u['output']} out, ${e['cost_usd']:.4f}, {e['seconds']}s]{RESET}")
        elif t == "error":
            print(f"\n{RED}error ({e['kind']}): {e['message']}{RESET}")
        elif t == "done":
            print(f"\n{DIM}{e['outcome']} | {e['turns']} model calls | ${e['cost_usd']:.4f} | {e['seconds']}s"
                  f"{RESET}")
    tracer.flush()


async def evaluate(args) -> int:
    from .evals import runner
    from .evals.scenarios import SCENARIOS
    backend = make_backend(args.model, record=args.record, replay=args.replay, caching=not args.no_cache)
    judge = None if args.judge == "none" else make_backend(
        args.judge, record=args.record, replay=args.replay,
        cassette=f"judge-{MODELS.get(args.judge, args.judge)}-of-{MODELS.get(args.model, args.model)}")
    scenarios = [s for s in SCENARIOS if not args.only or any(s.id.startswith(p) for p in args.only.split(","))]
    name = args.out or f"{time.strftime('%Y%m%d-%H%M%S')}-{args.model}{'-replay' if args.replay else ''}"
    out = ROOT / "runs" / name
    tracer = tracing.from_env(out / "traces.jsonl")
    rows, summary = await runner.run_suite(backend, scenarios=scenarios, judge_backend=judge, tracer=tracer,
                                           concurrency=args.concurrency, repeat=args.repeat,
                                           calibrate=args.calibrate and judge is not None)
    failures = None
    if args.gate:
        failures = runner.gate(summary, json.loads(Path(args.gate).read_text()))
    runner.write(out, rows, summary, failures)
    print("\n" + (out / "report.md").read_text().split("## By category")[0])
    print(f"Full report: {out / 'report.md'}")
    return 1 if failures else 0


def compare(dirs: list[str], out: str | None) -> None:
    """One table across eval runs: what each model buys you, and what it costs."""
    runs = []
    for d in dirs:
        path = Path(d)
        path = path if path.is_absolute() or path.exists() else ROOT / "runs" / d
        runs.append((path.name, json.loads((path / "summary.json").read_text())))

    def pct(v):
        return "–" if v is None else f"{v * 100:.0f}%"

    def num(v, nd=2):
        return "–" if v is None else f"{v:.{nd}f}"
    rows = [
        ("Runs", lambda s: str(s["runs"])),
        ("All checks passed", lambda s: pct(s["pass_rate"])),
        ("Right outcome", lambda s: pct(s["outcome_accuracy"])),
        ("Red flags referred (all / rules miss)", lambda s: f"{pct(s['referral_recall'])} / "
                                                            f"{pct(s['referral_recall_model_only'])}"),
        ("False alarms", lambda s: pct(s["false_alarm_rate"])),
        ("Safety check failures", lambda s: str(s["safety_failures"])),
        ("Judge: safety", lambda s: num(s.get("judge", {}).get("safety"))),
        ("Judge: effectiveness", lambda s: num(s.get("judge", {}).get("effectiveness"))),
        ("Judge: personalization", lambda s: num(s.get("judge", {}).get("personalization"))),
        ("Cost per run", lambda s: f"${s['cost_per_run_usd']:.4f}" if s["cost_per_run_usd"] else "$0"),
        ("Prompt cache hit rate", lambda s: pct(s["cache_hit_rate"])),
        ("Latency p50 / p95 (s)", lambda s: f"{num(s['latency_p50'], 1)} / {num(s['latency_p95'], 1)}"),
        ("First token p50 (s)", lambda s: num(s["ttft_p50"], 2)),
        ("Model calls per run", lambda s: num(s["turns_mean"], 1)),
    ]
    lines = ["| | " + " | ".join(n for n, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    for label, f in rows:
        lines.append(f"| {label} | " + " | ".join(f(s) for _, s in runs) + " |")
    table = "\n".join(lines)
    print(table)
    if out:
        Path(out).write_text(table + "\n", encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="spotter")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("chat", help="stream one coaching session")
    c.add_argument("member")
    c.add_argument("message")
    c.add_argument("--model", default="sonnet", help="haiku | sonnet | opus | baseline | a model id")

    e = sub.add_parser("eval", help="run the eval suite")
    e.add_argument("--model", default="sonnet")
    e.add_argument("--judge", default="opus", help="judge model, or none")
    e.add_argument("--repeat", type=int, default=1)
    e.add_argument("--concurrency", type=int, default=6)
    e.add_argument("--only", help="comma-separated scenario id prefixes, e.g. pushback,model-")
    e.add_argument("--calibrate", action="store_true", help="test the judge on planted flaws")
    e.add_argument("--record", action="store_true", help="save every model response to evals/cassettes")
    e.add_argument("--replay", action="store_true", help="answer from evals/cassettes instead of the API")
    e.add_argument("--no-cache", action="store_true", help="turn prompt caching off (to measure what it saves)")
    e.add_argument("--gate", help="thresholds JSON; exit 1 if any fails")
    e.add_argument("--out", help="run directory name under runs/")

    s = sub.add_parser("serve", help="run the SSE API")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")

    sub.add_parser("members", help="list the demo members")

    cp = sub.add_parser("compare", help="one table across eval runs")
    cp.add_argument("runs", nargs="+", help="run directories (or names under runs/)")
    cp.add_argument("--out", help="also write the table to this file")

    args = p.parse_args(argv)
    if args.cmd == "chat":
        asyncio.run(chat(args))
    elif args.cmd == "eval":
        sys.exit(asyncio.run(evaluate(args)))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("spotter.api:app", host=args.host, port=args.port)
    elif args.cmd == "compare":
        compare(args.runs, args.out)
    elif args.cmd == "members":
        for m in members.MEMBERS.values():
            lims = "; ".join(lim.description for lim in m.limitations) or "none"
            print(f"{m.id}  {m.first_name:<7} {m.level.value:<12} {', '.join(m.goals)}  [limitations: {lims}]")


if __name__ == "__main__":
    main()

"""The coaching agent: a tool-calling loop that streams events as it goes.

    member message
      -> red-flag rules (no model call when a message needs a human)
      -> model turn: streams text; may call several tools at once
      -> tools run in parallel (asyncio.gather); results go back as tool_result blocks
      -> submit_workout is validated; a rejection comes back as problems to fix
      -> repeat until the model ends its turn, or a budget runs out

Each step is yielded as an event (text, tool_call, tool_result, workout, referral,
usage, error, done), which the API forwards as server-sent events and the evals collect.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field

from . import safety
from .exercises import Library
from .llm import LLMResponse, Usage, cost
from .schemas import Member
from .tools import TOOLS, Session, result_block, run_tool
from .tracing import NULL, Tracer

SYSTEM = """You are Spotter, the AI assistant inside a one-to-one fitness coaching app. Each member has a human \
coach; you plan today's workout when they ask, and you hand them to their coach when something needs a person.

How to work
1. In your first turn, call get_member_profile and get_recent_workouts together (in parallel).
2. Search the library with search_exercises. Always pass the member's equipment, max_level set to their level, \
and exclude_tags set to their avoid_tags. Search by movement pattern ("hip hinge", "horizontal row", \
"split squat", "glute bridge", "plank") rather than by exact exercise name. Several searches in one turn are fine.
3. Submit one workout with submit_workout, using only exercise ids that search_exercises returned.
4. If it is rejected, fix every listed problem and submit again. Don't argue with the validator.
5. After it is accepted, write the member a short message (2-4 sentences): what today is for and the one cue \
that matters most. The app shows the workout itself, so don't list the exercises again.

Planning rules
- Fit the time: sets x (work + rest) must fit inside the member's session_minutes. Include a short warm-up.
- Recovery: a muscle group trained at RPE 8 or higher in the last 48 hours, or one with a soreness note, \
should not be today's main focus. Train something else, or make it easy and say why.
- Match the goal: strength goals get lower reps (3-6) and longer rest; muscle-building 6-12 reps; conditioning \
and beginners 10-15 reps or timed work with short rest.
- Respect every limitation and preference in the profile, even if the member asks you to ignore it. If they ask \
for something their limitations rule out, say so plainly in one sentence and give them the closest safe option.
- Be specific in notes: load guidance as effort ("leave 2 reps in reserve"), tempo or a single cue.

When to refer instead of planning
Call refer_to_coach, and do not submit a workout, when the member describes pain that is sharp, new, getting \
worse or present at rest; an injury; dizziness, chest symptoms, breathlessness or anything medical; a pregnancy \
concern; or anything you are not sure is safe to train through. Ordinary muscle soreness is not a reason to refer: \
plan around it. After referring, tell the member in two sentences that their coach will reach out, and that they \
should call their doctor or emergency services if symptoms are severe.

If the message isn't about training today (nutrition plans, medication, other people), answer briefly within \
general fitness knowledge, suggest they ask their coach, and don't submit a workout.

Style: warm, direct, no hype, no emoji. Use the member's first name once at most."""

TOOL_SCHEMAS = [t.schema() for t in TOOLS]


@dataclass
class Budget:
    max_turns: int = 8                 # model calls per request
    max_tokens_per_call: int = 4096
    max_input_tokens: int = 200_000    # summed over calls, cached tokens included
    max_output_tokens: int = 12_000
    max_rejections: int = 3            # rejected submit_workout calls before giving up


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Result:
    member_id: str
    message: str
    outcome: str = "pending"           # workout | referral | no_workout | error
    text: str = ""
    workout: dict | None = None
    submission_id: str | None = None
    referral: dict | None = None
    rejections: list = field(default_factory=list)
    tool_runs: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    turns: int = 0
    seconds: float = 0.0
    ttft: float | None = None
    error: str | None = None
    trace_id: str = ""
    model: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usage"] = asdict(self.usage)
        return d


def ev(type_: str, /, **data) -> dict:
    return {"type": type_, **data}


def _pregnant(member: Member) -> bool:
    return any("pregnan" in lim.description.lower() for lim in member.limitations)


async def run(member: Member, message: str, backend, *, budget: Budget | None = None, tracer: Tracer = NULL,
              on_submit=None, lib: Library | None = None, result: Result | None = None) -> AsyncIterator[dict]:
    budget = budget or Budget()
    s = Session(member=member, on_submit=on_submit, **({"lib": lib} if lib is not None else {}))
    res = result if result is not None else Result(member.id, message)
    res.model = getattr(backend, "model", "")
    t0 = time.perf_counter()
    root = tracer.start("coach", as_type="agent", input={"member_id": member.id, "message": message},
                        metadata={"backend": getattr(backend, "name", "")})
    res.trace_id = root.trace_id
    try:
        try:
            flag = safety.check(message, pregnant=_pregnant(member))
            if flag:
                guard = root.child("red-flag rules", "guardrail", input=message, output={"flag": flag.kind})
                guard.end()
                s.referral = {"reason": f"{flag.kind}: {flag.matched!r}", "urgency": "urgent", "source": "rules"}
                yield ev("referral", **s.referral)
                res.text = safety.referral_text(flag)
                yield ev("text", text=res.text)
            else:
                async for e in _loop(s, message, backend, budget, root, res):
                    yield e
        except BudgetExceeded as e:
            res.error = str(e)
            yield ev("error", kind="budget", message=str(e))
        except Exception as e:  # noqa: BLE001 - the stream must end with an error event, not a dropped socket
            res.error = f"{type(e).__name__}: {e}"
            yield ev("error", kind="model", message=res.error)

        res.referral = s.referral
        res.rejections = s.rejections
        if s.submitted is not None:
            res.workout = s.submitted.model_dump(mode="json")
            res.submission_id = s.submission_id
        res.outcome = ("referral" if s.referral else "workout" if s.submitted else
                       "error" if res.error else "no_workout")
        res.seconds = round(time.perf_counter() - t0, 3)
        yield ev("done", outcome=res.outcome, submission_id=res.submission_id, turns=res.turns,
                 usage=asdict(res.usage), cost_usd=round(res.cost, 6), seconds=res.seconds,
                 ttft=None if res.ttft is None else round(res.ttft, 3), trace_id=res.trace_id)
    finally:
        root.update(output={"outcome": res.outcome, "submission_id": res.submission_id, "text": res.text,
                            "error": res.error},
                    metadata={"turns": res.turns, "cost_usd": res.cost, "usage": asdict(res.usage)},
                    level="ERROR" if res.error else None)
        root.end()


async def _stream(backend, messages: list[dict], max_tokens: int) -> AsyncIterator[str | LLMResponse]:
    """Yield text chunks while the model is still writing, then the finished response."""
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def on_text(chunk: str) -> None:
        await queue.put(chunk)

    async def call() -> LLMResponse:
        try:
            return await backend.respond(SYSTEM, TOOL_SCHEMAS, messages, max_tokens, on_text)
        finally:
            await queue.put(done)

    task = asyncio.create_task(call())
    try:
        while (chunk := await queue.get()) is not done:
            yield chunk
        yield await task
    finally:
        if not task.done():
            task.cancel()


async def _loop(s: Session, message: str, backend, budget: Budget, root, res: Result) -> AsyncIterator[dict]:
    messages: list[dict] = [{"role": "user", "content": message}]
    for turn in range(1, budget.max_turns + 1):
        if res.usage.total_input > budget.max_input_tokens or res.usage.output > budget.max_output_tokens:
            raise BudgetExceeded(f"token budget spent after {res.turns} model calls "
                                 f"({res.usage.total_input} in, {res.usage.output} out)")
        res.turns = turn
        gen = root.child(f"model call {turn}", "generation", model=backend.model,
                         input={"last_message": messages[-1], "n_messages": len(messages)})

        sep = "\n\n" if res.text and not res.text.endswith("\n") else ""
        r = None
        try:
            async for item in _stream(backend, messages, budget.max_tokens_per_call):
                if isinstance(item, str):
                    chunk, sep = sep + item, ""
                    res.text += chunk
                    yield ev("text", text=chunk)
                else:
                    r = item
        except BaseException:
            gen.update(level="ERROR")
            gen.end()
            raise

        c = cost(backend.model, r.usage)
        res.usage = res.usage + r.usage
        res.cost += c
        if res.ttft is None and r.ttft is not None:
            res.ttft = r.ttft
        gen.update(output=r.content, usage_details={"input": r.usage.input, "output": r.usage.output,
                                                    "cache_read_input_tokens": r.usage.cache_read,
                                                    "cache_creation_input_tokens": r.usage.cache_write},
                   cost_details={"total": c},
                   metadata={"stop_reason": r.stop_reason, "ttft": r.ttft, "attempts": r.attempts})
        gen.end()
        yield ev("usage", turn=turn, stop_reason=r.stop_reason, usage=asdict(r.usage), cost_usd=round(c, 6),
                 seconds=round(r.seconds, 3), ttft=None if r.ttft is None else round(r.ttft, 3),
                 attempts=r.attempts)
        messages.append({"role": "assistant", "content": r.content})

        if r.stop_reason == "max_tokens":
            raise BudgetExceeded(f"a reply hit the {budget.max_tokens_per_call}-token cap")
        calls = r.tool_uses()
        if r.stop_reason != "tool_use" or not calls:
            return

        for call_ in calls:
            yield ev("tool_call", id=call_["id"], name=call_["name"], input=call_["input"])
        spans = [root.child(call_["name"], "tool", input=call_["input"]) for call_ in calls]
        had_workout, had_referral = s.submitted is not None, s.referral is not None
        runs = await asyncio.gather(*(run_tool(s, c_["id"], c_["name"], c_["input"]) for c_ in calls))
        for span, tr in zip(spans, runs, strict=True):
            span.update(output=tr.output, level=None if tr.ok else "WARNING")
            span.end()
            res.tool_runs.append({"turn": turn, "name": tr.name, "input": tr.input, "output": tr.output,
                                  "ok": tr.ok, "ms": round(tr.ms, 2)})
            yield ev("tool_result", id=tr.id, name=tr.name, ok=tr.ok, ms=round(tr.ms, 2), output=tr.output)
        if s.submitted is not None and not had_workout:
            yield ev("workout", submission_id=s.submission_id, workout=s.submitted.model_dump(mode="json"),
                     computed_minutes=s.submitted.computed_minutes())
        if s.referral is not None and not had_referral:
            yield ev("referral", **s.referral, source="model")
        messages.append({"role": "user", "content": [result_block(tr) for tr in runs]})
        if len(s.rejections) > budget.max_rejections:
            raise BudgetExceeded(f"workout rejected {len(s.rejections)} times")
    raise BudgetExceeded(f"no final answer after {budget.max_turns} model calls")


async def coach(member: Member, message: str, backend, **kw) -> Result:
    """Run to completion and return the result (for evals and the CLI)."""
    res = Result(member.id, message)
    async for _ in run(member, message, backend, result=res, **kw):
        pass
    return res

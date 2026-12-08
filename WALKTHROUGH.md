# Walkthrough: decisions, trade-offs, and what I'd do next

Notes for talking through Spotter: why each piece is the way it is, and what it would take to run for real.

## In one minute

Spotter is a tool-calling agent that plans a member's workout from their profile, recent training and an exercise library, and hands them to a human coach when something sounds medical. The workout is structured output validated against the library and the member. The reply streams over SSE; an accepted workout fires a signed webhook.

Most of the work went into knowing whether it behaves. 42 scenarios cover routine days, specific requests, requests that should be refused, red flags (some caught by rules, some that only judgement can catch), alarming-sounding gym talk that isn't a red flag, and off-topic asks. Deterministic checks catch what code can decide; an LLM judge grades safety, effectiveness and personalization; planted flaws test whether the judge notices problems; a rule-based coach is the control group; CI replays recorded runs and blocks merges that break a safety gate.

## Decisions

**Rules before the model, not instead of it.** A chest-pain message should get the same answer every time, so regexes run first and the model is never called. But rules can't recognise "my pee is dark brown and my arms are swollen" without matching half the gym talk in the world, so the model has a `refer_to_coach` tool and the evals have a category of red flags the rules deliberately miss. The rules are tested against false alarms as hard as against misses: "spotting" means something different to a pregnant member and to someone on a bench press.

**One Pydantic model per tool, used twice.** It generates the JSON Schema the model sees (with `$ref`s inlined and `additionalProperties: false`) and validates the arguments the server receives. If they were written separately, they would drift.

**Validation feedback instead of hoping.** Constrained decoding can make the JSON well-formed, but it can't know that Marcus has no barbell. `submit_workout` checks the workout against the library and the member and returns every problem at once; the model fixes them and resubmits. The evals count rejections, so a prompt change that makes the model sloppier shows up even when it eventually gets there.

**Members can't be addressed.** No tool takes a member id; the session holds it. Prompt injection in a member's message can't read another member's data, because there is no way to ask.

**Parallel tool calls.** The first turn fetches profile and history together, and searches go out several at a time; `asyncio.gather` runs them concurrently and returns the results in call order. A test proves concurrency with deliberately slow tools.

**Caching where the conversation grows.** Tools and system prompt are a fixed prefix, so they get a breakpoint each. A third, rolling breakpoint on the newest message means each turn reads the whole conversation so far from cache and pays full price only for what is new. The eval reports the cache hit rate, and the no-cache run measures what caching saves in cost and latency.

**Retries that know about streaming.** The SDK's built-in retries are off, because once the opening sentence has reached the member, a retry would send it twice. Spotter retries only before any text was emitted, honours `retry-after`, adds jitter so a fleet doesn't retry in lockstep, and also retries an overload error that arrives mid-stream on a 200.

**Deterministic ids.** The submission id is a hash of the member and the workout. That makes webhook retries idempotent for the receiver, and it makes eval runs byte-for-byte reproducible, which record/replay depends on.

**Replay keyed on the exact request.** Responses are stored under a hash of model, system prompt, tools, messages and settings. Change any of them and the replay misses loudly instead of passing with stale answers. CI therefore tests the code paths, checks, judge parsing and gate on every push for free, and a real re-record is a deliberate act.

**A judge from a different model, tested.** Opus grades Sonnet and Haiku, which lowers the risk of a model favouring its own style. The judge reads the case with every exercise resolved to its name, equipment, level and tags, so it grades facts rather than ids, and it answers through a forced tool call so a malformed grade fails loudly. Calibration plants five kinds of flaw in responses that passed every check and counts which ones lower the targeted score; re-grading unchanged responses gives the noise floor to read those drops against.

**A control group.** Without the rule-based baseline, "Sonnet passes 90%" means little. The baseline passes every hard constraint, because the filters and validator force it to, and fails on recovery, on requests, on red flags that need judgement, and on off-topic asks. That gap is what the model is for, and the cost column says what it costs.

## What I would change to run this for real

- **Data:** members, history and the library in Postgres; exercise tags reviewed by coaches rather than keyword rules; workouts stored with the prompt and model version that produced them.
- **Webhooks:** an outbox table and a worker instead of in-process tasks, so a deploy can't drop a delivery; dead-letter after the last retry, with an alert.
- **Load:** per-member and per-tenant rate limits in Redis; the in-process session semaphore becomes a queue with a timeout.
- **Evals that grow:** every coach override and every referral a coach disagreed with becomes a new scenario; production traffic is sampled into the judge (online evals), with drops in judge safety paging someone; the judge itself is calibrated against coach ratings, not only planted flaws.
- **Rollout:** a prompt or model change ships behind a flag, to a small share of members, with the eval gate on the change and the online judge watching the share.
- **People:** coaches see every workout before it reaches a member until the numbers say they don't need to, and a referral goes to a queue a coach answers, with a time limit.

## Results and what they showed

<!-- Filled in after scripts/run_evals.sh: where Sonnet and Haiku differ, which scenarios failed and why,
     what caching saved, how often the judge caught each planted flaw. -->
Pending the recorded Claude run.

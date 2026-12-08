"""Model backends: Claude with prompt caching, retries and streaming, plus record/replay and scripted test doubles.

    AnthropicBackend   Claude via the official SDK (streaming). Caches the tools, the system prompt and the
                       conversation so far, retries transient errors with jittered backoff, and reports
                       time-to-first-token, tokens (cached and uncached) and cost for every call.
    RecordingBackend   wraps a backend and saves every request/response pair to a JSONL cassette.
    ReplayBackend      answers from a cassette: deterministic evals in CI, with no API key and no cost.
    ScriptedBackend    a Python function standing in for the model, for unit tests.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OnText = Callable[[str], Awaitable[None]]

# USD per million tokens (input, output), platform.claude.com/docs/en/about-claude/pricing, December 2026.
# Haiku 5.5's rate is for prompts up to 100k tokens; Spotter's prompts stay far below that.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
CACHE_WRITE = 1.25                                                   # 5-minute cache write, x base input price
CACHE_READ = {"claude-sonnet-5-5": 0.05, "claude-opus-5-5": 0.05}    # x base input price; 0.1 otherwise


@dataclass
class Usage:
    input: int = 0          # uncached input tokens
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, o: Usage) -> Usage:
        return Usage(self.input + o.input, self.output + o.output, self.cache_read + o.cache_read,
                     self.cache_write + o.cache_write)

    @property
    def total_input(self) -> int:
        return self.input + self.cache_read + self.cache_write


def cost(model: str, u: Usage) -> float:
    if model not in PRICES:
        return 0.0
    pin, pout = PRICES[model]
    read = CACHE_READ.get(model, 0.10)
    return (u.input * pin + u.cache_write * pin * CACHE_WRITE + u.cache_read * pin * read + u.output * pout) / 1e6


@dataclass
class LLMResponse:
    content: list[dict]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    seconds: float = 0.0
    ttft: float | None = None
    attempts: int = 1

    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    def tool_uses(self) -> list[dict]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class BackendError(RuntimeError):
    pass


def request_key(model: str, system: str, tools: list[dict], messages: list[dict], max_tokens: int,
                tool_choice: dict | None) -> str:
    blob = json.dumps({"model": model, "system": system, "tools": tools, "messages": messages,
                       "max_tokens": max_tokens, "tool_choice": tool_choice}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def with_cache_breakpoints(system: str, tools: list[dict], messages: list[dict]) -> tuple[list, list, list]:
    """Three cache breakpoints: the tools, the system prompt, and the newest message.

    The rolling breakpoint on the newest message means each turn of the agent loop reads the
    whole conversation so far from cache and pays full price only for what is new."""
    sys_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    tools = copy.deepcopy(tools)
    if tools:
        tools[-1]["cache_control"] = {"type": "ephemeral"}
    messages = copy.deepcopy(messages)
    if messages:
        last = messages[-1]
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        if last["content"]:
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return sys_blocks, tools, messages


RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
RETRY_STREAM_ERRORS = {"overloaded_error", "api_error", "rate_limit_error"}   # sent mid-stream, on a 200


def _retryable(e: Exception) -> tuple[bool, float | None]:
    import anthropic
    if isinstance(e, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return True, None
    if isinstance(e, anthropic.APIStatusError) and e.status_code == 200:
        body = e.body if isinstance(e.body, dict) else {}
        return (body.get("error") or {}).get("type") in RETRY_STREAM_ERRORS, None
    if isinstance(e, anthropic.APIStatusError) and e.status_code in RETRY_STATUS:
        ra = e.response.headers.get("retry-after") if e.response is not None else None
        try:
            return True, float(ra) if ra is not None else None
        except ValueError:
            return True, None
    return False, None


class AnthropicBackend:
    def __init__(self, model: str = "claude-sonnet-5-5", caching: bool = True, max_retries: int = 4,
                 timeout: float = 60.0, base_delay: float = 1.0, api_key: str | None = None,
                 base_url: str | None = None, client: Any = None):
        from anthropic import AsyncAnthropic
        self.model, self.caching, self.max_retries, self.base_delay = model, caching, max_retries, base_delay
        # the SDK's own retries are off: ours add jitter, honour retry-after, and never retry a half-streamed reply
        self.client = client or AsyncAnthropic(api_key=api_key, base_url=base_url, max_retries=0, timeout=timeout)
        self.name = f"anthropic:{model}{'' if caching else ':nocache'}"

    async def respond(self, system: str, tools: list[dict], messages: list[dict], max_tokens: int = 2048,
                      on_text: OnText | None = None, tool_choice: dict | None = None) -> LLMResponse:
        if self.caching:
            sys_arg, tools_arg, msgs_arg = with_cache_breakpoints(system, tools, messages)
        else:
            sys_arg, tools_arg, msgs_arg = system, tools, messages
        kwargs = {"model": self.model, "max_tokens": max_tokens, "system": sys_arg, "messages": msgs_arg}
        if tools_arg:
            kwargs["tools"] = tools_arg
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        attempt = 0
        while True:
            attempt += 1
            emitted = False
            t0 = time.perf_counter()
            ttft = None
            try:
                async with self.client.messages.stream(**kwargs) as stream:
                    async for event in stream:
                        if event.type in ("text", "input_json") and ttft is None:
                            ttft = time.perf_counter() - t0
                        if event.type == "text" and on_text is not None and event.text:
                            emitted = True
                            await on_text(event.text)
                    msg = await stream.get_final_message()
            except Exception as e:  # noqa: BLE001
                ok, retry_after = _retryable(e)
                if not ok or emitted or attempt > self.max_retries:
                    raise
                delay = retry_after if retry_after is not None else \
                    min(30.0, self.base_delay * 2 ** (attempt - 1)) * random.uniform(0.5, 1.0)
                await asyncio.sleep(delay)
                continue
            u = msg.usage
            usage = Usage(u.input_tokens or 0, u.output_tokens or 0, getattr(u, "cache_read_input_tokens", 0) or 0,
                          getattr(u, "cache_creation_input_tokens", 0) or 0)
            content = []
            for b in msg.content:
                if b.type == "text" and b.text:       # the API rejects empty text blocks sent back to it
                    content.append({"type": "text", "text": b.text})
                elif b.type == "tool_use":
                    content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            return LLMResponse(content, msg.stop_reason or "", usage, self.model, time.perf_counter() - t0, ttft,
                               attempt)


class RecordingBackend:
    """Passes calls through and appends each (request key, response) to a JSONL cassette."""

    def __init__(self, inner, path: str | Path):
        self.inner, self.path = inner, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model = getattr(inner, "model", "")
        self.name = f"record:{inner.name}"
        self._lock = asyncio.Lock()

    async def respond(self, system, tools, messages, max_tokens=2048, on_text=None, tool_choice=None):
        r = await self.inner.respond(system, tools, messages, max_tokens, on_text, tool_choice)
        key = request_key(self.model, system, tools, messages, max_tokens, tool_choice)
        async with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": {**asdict(r), "usage": asdict(r.usage)}}) + "\n")
        return r


class CassetteMiss(BackendError):
    pass


class ReplayBackend:
    def __init__(self, path: str | Path, model: str):
        self.model = model
        self.name = f"replay:{model}"
        self.responses: dict[str, dict] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.responses[rec["key"]] = rec["response"]

    async def respond(self, system, tools, messages, max_tokens=2048, on_text=None, tool_choice=None):
        key = request_key(self.model, system, tools, messages, max_tokens, tool_choice)
        if key not in self.responses:
            raise CassetteMiss("no recorded response for this request: the prompt, tools or data changed since "
                               "recording; re-record with `spotter eval --record`")
        d = dict(self.responses[key])
        usage = Usage(**d.pop("usage"))
        r = LLMResponse(usage=usage, **d)
        if on_text:
            for chunk in _chunks(r.text()):
                await on_text(chunk)
        return r


class ScriptedBackend:
    """policy(system, tools, messages) -> LLMResponse. Text is streamed in small chunks like the real thing."""

    def __init__(self, policy: Callable[..., LLMResponse], model: str = "scripted"):
        self.policy, self.model, self.name = policy, model, f"scripted:{model}"

    async def respond(self, system, tools, messages, max_tokens=2048, on_text=None, tool_choice=None):
        r = self.policy(system, tools, messages)
        if on_text:
            for chunk in _chunks(r.text()):
                await on_text(chunk)
        return r


def _chunks(text: str, n: int = 12):
    for i in range(0, len(text), n):
        yield text[i:i + n]

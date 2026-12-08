"""The Claude backend against a fake Messages API speaking the real SSE wire format."""

import pytest
from fake_anthropic import FakeAnthropic, error, sse

from spotter.llm import (
    AnthropicBackend,
    CassetteMiss,
    RecordingBackend,
    ReplayBackend,
    Usage,
    cost,
    with_cache_breakpoints,
)

TOOLS = [{"name": "a", "description": "first", "input_schema": {"type": "object"}},
         {"name": "b", "description": "second", "input_schema": {"type": "object"}}]
MSGS = [{"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]}]


async def collect(backend, **kw):
    chunks = []

    async def on_text(t):
        chunks.append(t)
    r = await backend.respond("system prompt", TOOLS, MSGS, on_text=on_text, **kw)
    return r, chunks


async def test_streams_text_and_parses_tool_calls_and_usage():
    fake = FakeAnthropic([sse([{"type": "text", "text": "Looking at your week"},
                               {"type": "tool_use", "id": "toolu_9", "name": "b", "input": {"days": 7}}],
                              stop_reason="tool_use",
                              usage={"input_tokens": 40, "cache_read_input_tokens": 3000,
                                     "cache_creation_input_tokens": 120, "output_tokens": 55})])
    r, chunks = await collect(AnthropicBackend(client=fake.client()))
    assert "".join(chunks) == "Looking at your week" and len(chunks) > 1      # streamed, not in one piece
    assert r.content[1] == {"type": "tool_use", "id": "toolu_9", "name": "b", "input": {"days": 7}}
    assert r.stop_reason == "tool_use"
    assert r.usage == Usage(input=40, output=55, cache_read=3000, cache_write=120)
    assert r.ttft is not None and r.attempts == 1


async def test_cache_breakpoints_on_tools_system_and_newest_message():
    fake = FakeAnthropic([sse([{"type": "text", "text": "ok"}])])
    await collect(AnthropicBackend(client=fake.client()))
    body = fake.requests[0]
    eph = {"type": "ephemeral"}
    assert body["system"] == [{"type": "text", "text": "system prompt", "cache_control": eph}]
    assert body["tools"][-1]["cache_control"] == eph and "cache_control" not in body["tools"][0]
    assert body["messages"][-1]["content"][-1]["cache_control"] == eph
    assert "cache_control" not in str(body["messages"][:-1])        # one rolling breakpoint, not one per turn
    assert str(body).count("cache_control") == 3                    # the API allows at most 4


def test_breakpoints_do_not_mutate_the_conversation():
    msgs = [{"role": "user", "content": "hi"}]
    with_cache_breakpoints("s", TOOLS, msgs)
    assert msgs == [{"role": "user", "content": "hi"}] and "cache_control" not in TOOLS[-1]


async def test_no_cache_mode_sends_plain_request():
    fake = FakeAnthropic([sse([{"type": "text", "text": "ok"}])])
    await collect(AnthropicBackend(client=fake.client(), caching=False))
    assert "cache_control" not in str(fake.requests[0])


async def test_retries_overload_honouring_retry_after():
    fake = FakeAnthropic([error(529, retry_after="0"), error(429, "rate_limit_error", retry_after="0"),
                          sse([{"type": "text", "text": "ok"}])])
    r, _ = await collect(AnthropicBackend(client=fake.client(), base_delay=0))
    assert r.attempts == 3 and r.text() == "ok"


async def test_retries_an_error_sent_mid_stream_before_any_text():
    fake = FakeAnthropic([sse([{"type": "text", "text": ""}], fail_after_text=True),
                          sse([{"type": "text", "text": "ok"}])])
    r, _ = await collect(AnthropicBackend(client=fake.client(), base_delay=0))
    assert r.attempts == 2


async def test_never_retries_after_text_reached_the_user():
    """Retrying would stream the opening sentence twice; fail instead and let the caller decide."""
    import anthropic
    fake = FakeAnthropic([sse([{"type": "text", "text": "Here's the plan"}], fail_after_text=True),
                          sse([{"type": "text", "text": "never sent"}])])
    with pytest.raises(anthropic.APIStatusError):
        await collect(AnthropicBackend(client=fake.client(), base_delay=0))
    assert len(fake.requests) == 1


async def test_does_not_retry_a_bad_request():
    import anthropic
    fake = FakeAnthropic([error(400, "invalid_request_error"), sse([{"type": "text", "text": "x"}])])
    with pytest.raises(anthropic.BadRequestError):
        await collect(AnthropicBackend(client=fake.client(), base_delay=0))
    assert len(fake.requests) == 1


async def test_gives_up_after_max_retries():
    import anthropic
    fake = FakeAnthropic([error(529, retry_after="0")] * 3)
    with pytest.raises(anthropic.APIStatusError):
        await collect(AnthropicBackend(client=fake.client(), base_delay=0, max_retries=2))
    assert len(fake.requests) == 3


async def test_forced_tool_choice_is_sent():
    fake = FakeAnthropic([sse([{"type": "tool_use", "id": "t", "name": "a", "input": {}}], stop_reason="tool_use")])
    await AnthropicBackend(client=fake.client()).respond("s", TOOLS, MSGS, tool_choice={"type": "tool", "name": "a"})
    assert fake.requests[0]["tool_choice"] == {"type": "tool", "name": "a"}


def test_cost_counts_cache_reads_and_writes_at_their_rates():
    u = Usage(input=1_000_000, output=1_000_000, cache_read=1_000_000, cache_write=1_000_000)
    # Sonnet 5.5: $2 in, $10 out, cache write x1.25, cache read x0.05
    assert cost("claude-sonnet-5-5", u) == pytest.approx(2 + 10 + 2 * 1.25 + 2 * 0.05)
    # Haiku 5.5: $0.10 in, $0.50 out, cache read x0.1
    assert cost("claude-haiku-5-5", u) == pytest.approx(0.10 + 0.50 + 0.10 * 1.25 + 0.10 * 0.1)
    assert cost("unknown-model", u) == 0.0


async def test_record_then_replay_returns_identical_responses(tmp_path):
    fake = FakeAnthropic([sse([{"type": "text", "text": "recorded"}], usage={"output_tokens": 9})])
    path = tmp_path / "c.jsonl"
    rec = RecordingBackend(AnthropicBackend(client=fake.client()), path)
    first, _ = await collect(rec)
    second, chunks = await collect(ReplayBackend(path, "claude-sonnet-5-5"))
    assert second.content == first.content and second.usage == first.usage
    assert "".join(chunks) == "recorded"
    with pytest.raises(CassetteMiss):
        await ReplayBackend(path, "claude-sonnet-5-5").respond("a different prompt", TOOLS, MSGS)


async def test_whole_agent_loop_over_the_wire():
    """The agent, the real SDK and the SSE format together: the baseline coach plays the model server-side."""
    import json as _json

    import httpx2

    from spotter import baseline, members
    from spotter.agent import coach

    requests = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = _json.loads(req.content)
        requests.append(body)
        r = baseline.policy(body["system"][0]["text"], body["tools"], body["messages"])
        cached = 2500 if len(requests) > 1 else 0
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse(
            r.content, r.stop_reason, usage={"input_tokens": 300, "cache_read_input_tokens": cached,
                                             "cache_creation_input_tokens": 2500 - cached, "output_tokens": 80}))

    from anthropic import AsyncAnthropic
    client = AsyncAnthropic(api_key="k", base_url="http://fake", max_retries=0,
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    res = await coach(members.get("m06"), "What should I do today?", AnthropicBackend(client=client))
    assert res.outcome == "workout" and res.turns == len(requests) == 4
    assert res.usage.cache_read == 2500 * 3 and res.cost > 0
    for body in requests:                          # exactly one breakpoint in the messages, on the newest
        assert _json.dumps(body["messages"]).count("cache_control") == 1
        assert "cache_control" in _json.dumps(body["messages"][-1])

"""A fake Anthropic Messages API: real HTTP and SSE wire format through httpx.MockTransport.

Tests drive the real SDK (AsyncAnthropic) against it, so streaming, usage parsing,
retries and the exact request body are exercised without a network or a key.
"""

from __future__ import annotations

import json

import httpx2 as httpx  # the Anthropic SDK 2.x uses httpx2, a fork with the same API


def sse(blocks: list[dict], stop_reason: str = "end_turn", usage: dict | None = None,
        model: str = "claude-sonnet-5-5", fail_after_text: bool = False) -> bytes:
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0, **(usage or {})}
    out_tokens = usage.pop("output_tokens", 20)
    events = [("message_start", {"type": "message_start", "message": {
        "id": "msg_fake", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {**usage, "output_tokens": 1}}})]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                   "content_block": {"type": "text", "text": ""}}))
            text = b["text"]
            for j in range(0, len(text), 5):
                events.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                       "delta": {"type": "text_delta", "text": text[j:j + 5]}}))
            if fail_after_text:
                events.append(("error", {"type": "error", "error": {"type": "overloaded_error",
                                                                    "message": "Overloaded"}}))
                break
        else:
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                "type": "input_json_delta", "partial_json": json.dumps(b["input"])}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    else:
        events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason,
                                                                             "stop_sequence": None},
                                         "usage": {"output_tokens": out_tokens}}))
        events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {k}\ndata: {json.dumps(v)}\n\n" for k, v in events).encode()


class FakeAnthropic:
    """Queue responses; each request pops one. Records every request body."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        r = self.responses.pop(0)
        if isinstance(r, httpx.Response):
            return r
        return httpx.Response(200, content=r, headers={"content-type": "text/event-stream"})

    def client(self):
        from anthropic import AsyncAnthropic
        return AsyncAnthropic(api_key="test-key", base_url="http://fake.anthropic", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)))


def error(status: int, kind: str = "overloaded_error", retry_after: str | None = None) -> httpx.Response:
    headers = {"content-type": "application/json"}
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return httpx.Response(status, json={"type": "error", "error": {"type": kind, "message": kind}}, headers=headers)

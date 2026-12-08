"""The SSE API and signed, retried webhooks."""

import asyncio
import json
import time

import httpx
from fastapi.testclient import TestClient

from spotter import baseline
from spotter.api import create_app
from spotter.webhooks import Webhook, sign, verify


def parse_sse(text: str) -> list[dict]:
    events = []
    for chunk in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in chunk.splitlines())
        events.append({"id": int(fields["id"]), "event": fields["event"], "data": json.loads(fields["data"])})
    return events


def test_coach_streams_server_sent_events():
    with TestClient(create_app(backend=baseline.backend())) as c:
        r = c.post("/v1/members/m02/coach", json={"message": "What should I do today?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e["id"] for e in events] == list(range(1, len(events) + 1))
    kinds = [e["event"] for e in events]
    assert kinds[0] == "usage" and kinds[-1] == "done" and "workout" in kinds
    assert kinds.index("tool_call") < kinds.index("tool_result") < kinds.index("workout")
    assert events[-1]["data"]["outcome"] == "workout"


def test_red_flag_over_the_api():
    with TestClient(create_app(backend=baseline.backend())) as c:
        events = parse_sse(c.post("/v1/members/m08/coach", json={"message": "chest felt tight on my walk"}).text)
    assert [e["event"] for e in events] == ["referral", "text", "done"]


def test_bad_requests():
    with TestClient(create_app(backend=baseline.backend())) as c:
        assert c.post("/v1/members/nobody/coach", json={"message": "hi"}).status_code == 404
        assert c.post("/v1/members/m01/coach", json={"message": ""}).status_code == 422
        assert c.post("/v1/members/m01/coach", json={"message": "x" * 2001}).status_code == 422
        assert c.get("/healthz").json()["exercises"] == 880


def test_sheds_load_with_429_when_sessions_are_full():
    app = create_app(backend=baseline.backend(), max_sessions=1)
    with TestClient(app) as c:
        asyncio.run(app.state.slots.acquire())       # one session in progress
        r = c.post("/v1/members/m01/coach", json={"message": "hi"})
        assert r.status_code == 429 and r.headers["retry-after"] == "2"
        app.state.slots.release()
        assert c.post("/v1/members/m01/coach", json={"message": "hi"}).status_code == 200


def test_signature_round_trip_and_rejections():
    body = b'{"event":"workout.submitted"}'
    h = sign(body, "s3cret")
    assert verify(h, body, "s3cret")
    assert not verify(h, body + b" ", "s3cret")                   # tampered body
    assert not verify(h, body, "other")                           # wrong secret
    assert not verify(sign(body, "s3cret", ts=int(time.time()) - 3600), body, "s3cret")   # replayed later
    assert not verify("garbage", body, "s3cret")


async def test_webhook_retries_server_errors_then_succeeds():
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        return httpx.Response(503 if len(seen) < 3 else 200)
    hook = Webhook("http://receiver/hook", "s3cret", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                   base_delay=0)
    d = await hook.deliver({"submission_id": "wk_1", "member_id": "m01"})
    assert d.ok and d.attempts == 3
    assert {r.headers["idempotency-key"] for r in seen} == {"wk_1"}          # same key every attempt
    assert all(verify(r.headers["spotter-signature"], r.content, "s3cret") for r in seen)


async def test_webhook_does_not_retry_a_rejection():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(400)
    hook = Webhook("http://r/h", "s", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), base_delay=0)
    d = await hook.deliver({"submission_id": "wk_2"})
    assert not d.ok and d.attempts == 1 and "rejected" in d.error


async def test_webhook_retries_network_errors_and_gives_up():
    def handler(req):
        raise httpx.ConnectError("refused")
    hook = Webhook("http://r/h", "s", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                   base_delay=0, max_attempts=4)
    d = await hook.deliver({"submission_id": "wk_3"})
    assert not d.ok and d.attempts == 4 and "ConnectError" in d.error


def test_end_to_end_workout_reaches_the_demo_receiver(monkeypatch):
    """Coach -> submit_workout -> signed webhook -> receiver verifies and stores it once."""
    monkeypatch.setenv("SPOTTER_WEBHOOK_SECRET", "s3cret")
    holder = {}

    async def via_app(req: httpx.Request):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=holder["app"]), base_url="http://t") as c:
            r = await c.post("/v1/webhooks/demo", content=req.content, headers=dict(req.headers))
        return httpx.Response(r.status_code, content=r.content)
    hook = Webhook("http://t/v1/webhooks/demo", "s3cret",
                   client=httpx.AsyncClient(transport=httpx.MockTransport(via_app)), base_delay=0)
    app = holder["app"] = create_app(backend=baseline.backend(), webhook=hook)
    with TestClient(app) as c:
        events = parse_sse(c.post("/v1/members/m09/coach", json={"message": "What should I do today?"}).text)
        sid = events[-1]["data"]["submission_id"]
        for _ in range(50):
            if app.state.received:
                break
            time.sleep(0.02)
    assert [r["key"] for r in app.state.received] == [sid]
    assert app.state.received[0]["payload"]["event"] == "workout.submitted"

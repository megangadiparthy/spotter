"""HTTP API: the coach as a server-sent-event stream.

    POST /v1/members/{member_id}/coach   {"message": "..."}  ->  text/event-stream
    GET  /v1/members                     the demo members
    GET  /healthz

Events, in order: text (streamed as the model writes), tool_call, tool_result, workout,
referral, usage, error, done. Every event has an id, so a client can tell where it was.

Configuration (environment):
    ANTHROPIC_API_KEY        use Claude; without it the rule-based baseline answers
    SPOTTER_MODEL            default claude-sonnet-5-5
    SPOTTER_WEBHOOK_URL      POST a signed workout.submitted event here (optional)
    SPOTTER_WEBHOOK_SECRET   HMAC secret for that signature
    SPOTTER_MAX_SESSIONS     concurrent coaching sessions before new ones get 429 (default 32)
    LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY   send traces to Langfuse
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import baseline, members, tracing
from .agent import Budget, run
from .exercises import library
from .webhooks import Webhook, verify


class CoachRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


def make_backend():
    if os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("SPOTTER_BACKEND", "anthropic") != "baseline":
        from .llm import AnthropicBackend
        return AnthropicBackend(model=os.environ.get("SPOTTER_MODEL", "claude-sonnet-5-5"))
    return baseline.backend()


def sse(event_id: int, event: dict) -> bytes:
    return f"id: {event_id}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


def create_app(backend=None, webhook: Webhook | None = None, tracer: tracing.Tracer | None = None,
               max_sessions: int | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        library()                                   # build the search index before the first request
        yield
        app.state.tracer.flush()

    app = FastAPI(title="Spotter", version="0.1.0", lifespan=lifespan)
    app.state.backend = backend or make_backend()
    url, secret = os.environ.get("SPOTTER_WEBHOOK_URL"), os.environ.get("SPOTTER_WEBHOOK_SECRET", "")
    app.state.webhook = webhook or (Webhook(url, secret) if url else None)
    app.state.tracer = tracer or tracing.from_env()
    limit = max_sessions or int(os.environ.get("SPOTTER_MAX_SESSIONS", "32"))
    app.state.slots = asyncio.Semaphore(limit)
    app.state.received = []                         # the demo webhook receiver's inbox

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "backend": app.state.backend.name, "exercises": len(library())}

    @app.get("/v1/members")
    async def list_members():
        return [{"id": m.id, "first_name": m.first_name, "level": m.level.value, "goals": m.goals}
                for m in members.MEMBERS.values()]

    @app.post("/v1/members/{member_id}/coach")
    async def coach(member_id: str, body: CoachRequest, request: Request):
        try:
            member = members.get(member_id)
        except KeyError:
            raise HTTPException(404, f"no member {member_id!r}") from None
        slots: asyncio.Semaphore = app.state.slots
        if slots.locked():
            raise HTTPException(429, "too many coaching sessions in progress; retry shortly",
                                headers={"retry-after": "2"})
        await slots.acquire()
        hook = app.state.webhook

        async def stream():
            try:
                n = 0
                async for event in run(member, body.message, app.state.backend, budget=Budget(),
                                       tracer=app.state.tracer, on_submit=hook.deliver if hook else None):
                    n += 1
                    yield sse(n, event)
                    if await request.is_disconnected():
                        break                       # closing the generator ends the trace and the model call
            finally:
                slots.release()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"cache-control": "no-cache", "x-accel-buffering": "no"})

    @app.post("/v1/webhooks/demo")
    async def demo_receiver(request: Request):
        """A receiver to point SPOTTER_WEBHOOK_URL at locally: verifies the signature, drops duplicates."""
        raw = await request.body()
        if not verify(request.headers.get("spotter-signature", ""), raw, secret):
            raise HTTPException(401, "bad signature")
        key = request.headers.get("idempotency-key", "")
        if any(r["key"] == key for r in app.state.received):
            return {"ok": True, "duplicate": True}
        app.state.received.append({"key": key, "payload": json.loads(raw)})
        return {"ok": True}

    return app


app = create_app()

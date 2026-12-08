"""Signed webhooks: tell another service a workout was submitted, and keep trying until it hears.

Signature: header `Spotter-Signature: t=<unix seconds>,v1=<hex HMAC-SHA256 of "<t>.<body>">`, the
scheme Stripe uses. Receivers check it with verify(), which also rejects stale timestamps
so a captured request can't be replayed later.

Delivery: up to 6 attempts with exponential backoff and jitter on network errors, 429 and
5xx; a 4xx means the receiver rejected the payload, so it is not retried. Every attempt
carries the same Idempotency-Key (the submission id), so a receiver that saw an earlier
attempt succeed can drop the duplicate.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import random
import time
from dataclasses import dataclass, field

import httpx

log = logging.getLogger("spotter.webhooks")


def sign(body: bytes, secret: str, ts: int | None = None) -> str:
    ts = int(time.time()) if ts is None else ts
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify(header: str, body: bytes, secret: str, tolerance: int = 300, now: int | None = None) -> bool:
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        ts = int(parts["t"])
        given = parts["v1"]
    except (KeyError, ValueError):
        return False
    now = int(time.time()) if now is None else now
    if abs(now - ts) > tolerance:
        return False
    expected = sign(body, secret, ts).split("v1=", 1)[1]
    return hmac.compare_digest(expected, given)


@dataclass
class Delivery:
    ok: bool
    attempts: int
    status: int | None = None
    error: str | None = None
    log: list[dict] = field(default_factory=list)


class Webhook:
    def __init__(self, url: str, secret: str, client: httpx.AsyncClient | None = None, max_attempts: int = 6,
                 base_delay: float = 0.5, timeout: float = 5.0):
        self.url, self.secret, self.max_attempts, self.base_delay = url, secret, max_attempts, base_delay
        self.client = client or httpx.AsyncClient(timeout=timeout)

    async def deliver(self, payload: dict, event: str = "workout.submitted") -> Delivery:
        body = json.dumps({"event": event, **payload}, separators=(",", ":"), ensure_ascii=False).encode()
        key = payload.get("submission_id", "")
        d = Delivery(ok=False, attempts=0)
        for attempt in range(1, self.max_attempts + 1):
            d.attempts = attempt
            headers = {"content-type": "application/json", "spotter-signature": sign(body, self.secret),
                       "idempotency-key": key, "spotter-attempt": str(attempt)}
            try:
                r = await self.client.post(self.url, content=body, headers=headers)
                d.status = r.status_code
                d.log.append({"attempt": attempt, "status": r.status_code})
                if r.status_code < 300:
                    d.ok = True
                    return d
                if r.status_code < 500 and r.status_code != 429:
                    d.error = f"receiver rejected the webhook ({r.status_code})"
                    log.warning("webhook %s rejected: %s", key, r.status_code)
                    return d
            except httpx.HTTPError as e:
                d.error = f"{type(e).__name__}: {e}"
                d.log.append({"attempt": attempt, "error": d.error})
            if attempt < self.max_attempts:
                await asyncio.sleep(self.base_delay * 2 ** (attempt - 1) * random.uniform(0.5, 1.0))
        log.error("webhook %s failed after %d attempts: %s", key, d.attempts, d.error or d.status)
        return d

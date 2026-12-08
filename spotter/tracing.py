"""Observability: every run is a trace of spans (the agent run, each model call, each tool call).

    JsonlTracer     always on in evals: one JSON line per finished span, so any run can be
                    inspected or diffed later with nothing but a text editor.
    LangfuseTracer  the same spans sent to Langfuse when LANGFUSE_PUBLIC_KEY and
                    LANGFUSE_SECRET_KEY are set; eval scores land on the same traces.
    MultiTracer     fans out to several.

Spans are created explicitly from their parent rather than through ambient context,
so parallel tool calls and concurrent eval runs can never attach to the wrong trace.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class Span:
    trace_id: str = ""

    def child(self, name: str, as_type: str = "span", **kw) -> Span:
        return self

    def update(self, **kw) -> None:
        pass

    def end(self) -> None:
        pass

    def score(self, name: str, value: float | str, comment: str | None = None) -> None:
        pass


class Tracer:
    def start(self, name: str, as_type: str = "agent", trace_id: str | None = None, **kw) -> Span:
        return Span()

    def score(self, trace_id: str, name: str, value: float | str, comment: str | None = None) -> None:
        """Attach an eval score to a finished trace."""

    def flush(self) -> None:
        pass


NULL = Tracer()


# --- JSONL ------------------------------------------------------------------------------

class _JsonlSpan(Span):
    def __init__(self, tracer: JsonlTracer, trace_id: str, parent: str | None, name: str, as_type: str, **kw):
        self.tracer, self.trace_id, self.parent = tracer, trace_id, parent
        self.id = uuid.uuid4().hex[:16]
        self.rec: dict[str, Any] = {"trace_id": trace_id, "span_id": self.id, "parent_id": parent, "name": name,
                                    "type": as_type, "start": time.time(), **_clean(kw)}

    def child(self, name, as_type="span", **kw):
        return _JsonlSpan(self.tracer, self.trace_id, self.id, name, as_type, **kw)

    def update(self, **kw):
        self.rec.update(_clean(kw))

    def end(self):
        self.rec["end"] = time.time()
        self.rec["ms"] = round((self.rec["end"] - self.rec["start"]) * 1e3, 1)
        self.tracer.write(self.rec)

    def score(self, name, value, comment=None):
        self.tracer.write({"trace_id": self.trace_id, "type": "score", "name": name, "value": value,
                           "comment": comment, "time": time.time()})


class JsonlTracer(Tracer):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def start(self, name, as_type="agent", trace_id=None, **kw):
        return _JsonlSpan(self, trace_id or uuid.uuid4().hex, None, name, as_type, **kw)

    def score(self, trace_id, name, value, comment=None):
        self.write({"trace_id": trace_id, "type": "score", "name": name, "value": value, "comment": comment,
                    "time": time.time()})

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _clean(kw: dict) -> dict:
    return {k: v for k, v in kw.items() if v is not None}


# --- Langfuse ---------------------------------------------------------------------------

class _LangfuseSpan(Span):
    def __init__(self, obs, client):
        self.obs, self.client = obs, client
        self.trace_id = obs.trace_id

    def child(self, name, as_type="span", **kw):
        return _LangfuseSpan(self.obs.start_observation(name=name, as_type=as_type, **_clean(kw)), self.client)

    def update(self, **kw):
        self.obs.update(**_clean(kw))

    def end(self):
        self.obs.end()

    def score(self, name, value, comment=None):
        self.client.create_score(trace_id=self.trace_id, name=name, value=value, comment=comment,
                                 data_type="NUMERIC" if isinstance(value, (int, float)) else "CATEGORICAL")


class LangfuseTracer(Tracer):
    def __init__(self, client=None):
        if client is None:
            from langfuse import Langfuse
            client = Langfuse()
        self.client = client

    def start(self, name, as_type="agent", trace_id=None, **kw):
        return _LangfuseSpan(self.client.start_observation(name=name, as_type=as_type, **_clean(kw)), self.client)

    def score(self, trace_id, name, value, comment=None):
        if trace_id:
            self.client.create_score(trace_id=trace_id, name=name, value=value, comment=comment,
                                     data_type="NUMERIC" if isinstance(value, (int, float)) else "CATEGORICAL")

    def flush(self):
        self.client.flush()


# --- fan-out ----------------------------------------------------------------------------

class _MultiSpan(Span):
    def __init__(self, spans: list[Span]):
        self.spans = spans
        self.trace_id = next((s.trace_id for s in spans if s.trace_id), "")

    def child(self, name, as_type="span", **kw):
        return _MultiSpan([s.child(name, as_type, **kw) for s in self.spans])

    def update(self, **kw):
        for s in self.spans:
            s.update(**kw)

    def end(self):
        for s in self.spans:
            s.end()

    def score(self, name, value, comment=None):
        for s in self.spans:
            s.score(name, value, comment)


class MultiTracer(Tracer):
    def __init__(self, tracers: list[Tracer]):
        self.tracers = tracers

    def start(self, name, as_type="agent", trace_id=None, **kw):
        # the first tracer picks the trace id and the rest reuse it, so one id finds the run everywhere
        first = self.tracers[0].start(name, as_type, trace_id, **kw)
        rest = [t.start(name, as_type, first.trace_id or trace_id, **kw) for t in self.tracers[1:]]
        return _MultiSpan([first, *rest])

    def score(self, trace_id, name, value, comment=None):
        for t in self.tracers:
            t.score(trace_id, name, value, comment)

    def flush(self):
        for t in self.tracers:
            t.flush()


def from_env(jsonl_path: str | Path | None = None) -> Tracer:
    tracers: list[Tracer] = []
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        tracers.append(LangfuseTracer())        # first: Langfuse assigns the trace id
    if jsonl_path:
        tracers.append(JsonlTracer(jsonl_path))
    if not tracers:
        return NULL
    return tracers[0] if len(tracers) == 1 else MultiTracer(tracers)

"""FastAPI service. Run:  uvicorn carecopilot.api:app --reload
Then open http://localhost:8000/docs for the interactive API."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agents import AGENTS
from .llm import get_client
from .platform import Platform
from .scribe import LLMExtractor, RuleExtractor

_client = get_client()
platform = Platform(LLMExtractor(_client) if _client else RuleExtractor())
app = FastAPI(title="Care Copilot", description="Human-in-the-loop AI agents for non-clinical care coordination")


class Conversation(BaseModel):
    transcript: str


class FieldReview(BaseModel):
    reviewer: str
    approve: bool = True
    value: Any = None


class ProvideInfo(BaseModel):
    reviewer: str
    value: Any


class DraftReview(BaseModel):
    reviewer: str
    approve: bool
    edits: dict[str, Any] | None = None


@app.post("/patients/{pid}/conversations")
def ingest(pid: str, body: Conversation):
    res = platform.ingest_conversation(pid, body.transcript)
    return {"proposed": [f.__dict__ for f in res.fields], "dropped_ungrounded": [f.__dict__ for f in res.dropped]}


@app.get("/patients/{pid}")
def get_patient(pid: str):
    if pid not in platform.patients:
        raise HTTPException(404, "unknown patient")
    return platform.patients[pid]


@app.post("/patients/{pid}/fields/{key}/review")
def review_field(pid: str, key: str, body: FieldReview):
    try:
        return platform.review_field(pid, key, body.reviewer, body.approve, body.value)
    except KeyError:
        raise HTTPException(404, "unknown field")


@app.put("/patients/{pid}/fields/{key}")
def provide(pid: str, key: str, body: ProvideInfo):
    platform.provide_info(pid, key, body.value, body.reviewer)
    return platform.patients[pid].fields[key]


@app.post("/patients/{pid}/agents/{agent}")
def run_agent(pid: str, agent: str):
    if agent not in AGENTS:
        raise HTTPException(404, f"unknown agent; choose from {list(AGENTS)}")
    out = platform.run_agent(pid, agent)
    return {"type": type(out).__name__, "result": out}


@app.get("/review-queue")
def queue():
    return platform.review_queue()


@app.post("/drafts/{draft_id}/review")
def review_draft(draft_id: str, body: DraftReview):
    try:
        return platform.review_draft(draft_id, body.reviewer, body.approve, body.edits)
    except KeyError:
        raise HTTPException(404, "unknown draft")
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/audit/{pid}")
def audit(pid: str):
    return [e for e in platform.audit if e.patient_id == pid]


@app.get("/alerts")
def alerts():
    """Safety escalations raised by the scribe, before any review."""
    return platform.alerts

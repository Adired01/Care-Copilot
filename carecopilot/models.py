"""Core data model.

The central idea: a patient's *context* is a set of fields, and every field
carries provenance (where it came from, the evidence quote) and a review
status. Agents only ever see APPROVED fields — a human signs off on the
facts before any agent acts on them.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


class FieldStatus(str, Enum):
    PROPOSED = "proposed"   # extracted by AI, waiting for a human
    APPROVED = "approved"   # confirmed by a coordinator (with the patient)
    REJECTED = "rejected"   # coordinator said it's wrong


class Source(str, Enum):
    SCRIBE = "scribe"            # extracted from a conversation
    EHR_IMPORT = "ehr_import"    # flat file / EHR extract
    COORDINATOR = "coordinator"  # typed in by a human


class ContextField(BaseModel):
    key: str
    value: Any
    source: Source
    status: FieldStatus = FieldStatus.PROPOSED
    evidence: str | None = None      # verbatim quote supporting the value
    confidence: float | None = None
    previous_value: Any = None       # approved value this proposal would replace
    updated_at: datetime = Field(default_factory=_now)
    reviewed_by: str | None = None


class Encounter(BaseModel):
    id: str = Field(default_factory=lambda: _id("enc"))
    kind: str = "call"
    transcript: str
    at: datetime = Field(default_factory=_now)


class PatientContext(BaseModel):
    patient_id: str
    summary: str = ""
    fields: dict[str, ContextField] = Field(default_factory=dict)
    encounters: list[Encounter] = Field(default_factory=list)

    def approved(self) -> dict[str, Any]:
        """The only view of the patient an agent is allowed to read."""
        return {k: f.value for k, f in self.fields.items() if f.status == FieldStatus.APPROVED}

    def pending(self) -> dict[str, ContextField]:
        return {k: f for k, f in self.fields.items() if f.status == FieldStatus.PROPOSED}


class NeedsInfo(BaseModel):
    """Returned instead of a draft when an agent can't do its job safely.

    The agent never guesses: it tells the coordinator exactly what is missing
    (or still waiting for review) and what to ask the patient.
    """
    agent: str
    patient_id: str
    missing: list[str] = Field(default_factory=list)
    pending_review: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)


class DraftStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class Draft(BaseModel):
    id: str = Field(default_factory=lambda: _id("drf"))
    agent: str
    patient_id: str
    title: str
    payload: dict[str, Any]
    flags: list[str] = Field(default_factory=list)       # e.g. escalate to clinician
    status: DraftStatus = DraftStatus.PENDING_REVIEW
    created_at: datetime = Field(default_factory=_now)
    reviewed_by: str | None = None
    edits: dict[str, Any] | None = None


class AuditEvent(BaseModel):
    at: datetime = Field(default_factory=_now)
    actor: str          # "system", "agent:<name>", or a coordinator id
    action: str
    patient_id: str
    detail: dict[str, Any] = Field(default_factory=dict)

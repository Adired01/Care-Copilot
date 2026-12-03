"""The central platform: owns patient context, runs the scribe, routes
agent tasks, and enforces human review at both ends.

    conversation --scribe--> PROPOSED fields --coordinator review--> APPROVED context
    APPROVED context --agent--> Draft --coordinator review--> approved, delivered by a human

Everything is written to an audit log. Storage is in-memory here; swap the
Repo for Postgres in production.
"""
from __future__ import annotations

from typing import Any

from .agents import AGENTS
from .models import (AuditEvent, ContextField, Draft, DraftStatus, Encounter, FieldStatus, NeedsInfo,
                     PatientContext, Source)
from .normalize import normalize
from .scribe import ExtractionResult, Extractor, RuleExtractor, run_scribe


class Platform:
    def __init__(self, extractor: Extractor | None = None):
        self.extractor = extractor or RuleExtractor()
        self.patients: dict[str, PatientContext] = {}
        self.drafts: dict[str, Draft] = {}
        self.audit: list[AuditEvent] = []
        self.alerts: list[dict[str, Any]] = []  # safety escalations, raised before any review

    # ---- helpers ---------------------------------------------------------
    def _log(self, actor: str, action: str, pid: str, **detail: Any) -> None:
        self.audit.append(AuditEvent(actor=actor, action=action, patient_id=pid, detail=detail))

    def patient(self, pid: str) -> PatientContext:
        if pid not in self.patients:
            self.patients[pid] = PatientContext(patient_id=pid)
            self._log("system", "patient_created", pid)
        return self.patients[pid]

    # ---- scribe ----------------------------------------------------------
    def ingest_conversation(self, pid: str, transcript: str) -> ExtractionResult:
        p = self.patient(pid)
        p.encounters.append(Encounter(transcript=transcript))
        res = run_scribe(transcript, self.extractor)
        for e in res.fields:
            cur = p.fields.get(e.key)
            approved = cur is not None and cur.status == FieldStatus.APPROVED
            if approved and normalize(e.key, cur.value) == normalize(e.key, e.value):
                continue  # nothing new
            # A conflicting value never silently replaces an approved fact: it becomes a
            # proposal (keeping the old value) and must be re-reviewed before agents use it.
            p.fields[e.key] = ContextField(key=e.key, value=e.value, source=Source.SCRIBE,
                                           evidence=e.evidence, confidence=e.confidence,
                                           previous_value=cur.value if approved else None)
        # Safety can't wait for paperwork review: a reported symptom raises an alert immediately.
        syms = next((e.value for e in res.fields if e.key == "symptoms_mentioned"), None)
        if syms:
            alert = {"patient_id": pid, "symptoms": syms,
                     "message": "Patient reported symptoms on a call. Escalate to a clinician today."}
            self.alerts.append(alert)
            self._log("agent:scribe", "escalation_alert", pid, symptoms=syms)
        self._log("agent:scribe", "fields_proposed", pid, keys=[e.key for e in res.fields],
                  dropped_ungrounded=[e.key for e in res.dropped])
        return res

    def import_record(self, pid: str, values: dict[str, Any], reviewer: str) -> None:
        """Flat-file / EHR import, treated as approved because it comes from the system of record."""
        p = self.patient(pid)
        for k, v in values.items():
            p.fields[k] = ContextField(key=k, value=v, source=Source.EHR_IMPORT, status=FieldStatus.APPROVED,
                                       reviewed_by=reviewer)
        self._log(reviewer, "record_imported", pid, keys=list(values))

    # ---- human review of facts ------------------------------------------
    def review_field(self, pid: str, key: str, reviewer: str, approve: bool = True, value: Any = None) -> ContextField:
        f = self.patient(pid).fields[key]
        if not approve and  f.previous_value is not None:
            f.value = f.previous_value
            f.status = FieldStatus.APPROVED
            f.previous_value = None
            f.reviewed_by = reviewer
            self._log(reviewer, "update_rejected_kept_previous", pid, key=key)
            return f
        if value is not None:
            f.value, f.source = value, Source.COORDINATOR
        f.status = FieldStatus.APPROVED if approve else FieldStatus.REJECTED
        f.reviewed_by = reviewer
        self._log(reviewer, "field_approved" if approve else "field_rejected", pid, key=key, edited=value is not None)
        return f

    def approve_all_pending(self, pid: str, reviewer: str) -> list[str]:
        keys = list(self.patient(pid).pending())
        for k in keys:
            self.review_field(pid, k, reviewer)
        return keys

    def provide_info(self, pid: str, key: str, value: Any, reviewer: str) -> None:
        """Answer a NeedsInfo question: the coordinator types it, so it's approved at once."""
        self.patient(pid).fields[key] = ContextField(key=key, value=value, source=Source.COORDINATOR,
                                                     status=FieldStatus.APPROVED, reviewed_by=reviewer)
        self._log(reviewer, "field_provided", pid, key=key)

    # ---- agents ----------------------------------------------------------
    def run_agent(self, pid: str, agent: str) -> Draft | NeedsInfo:
        out = AGENTS[agent].run(self.patient(pid))
        if isinstance(out, Draft):
            self.drafts[out.id] = out
            self._log(f"agent:{agent}", "draft_created", pid, draft_id=out.id, flags=out.flags)
        else:
            self._log(f"agent:{agent}", "needs_info", pid, missing=out.missing, pending=out.pending_review)
        return out

    # ---- human review of drafts -----------------------------------------
    def review_draft(self, draft_id: str, reviewer: str, approve: bool, edits: dict[str, Any] | None = None) -> Draft:
        d = self.drafts[draft_id]
        if d.status != DraftStatus.PENDING_REVIEW:
            raise ValueError(f"draft {draft_id} already {d.status.value}")
        if edits:
            d.edits = edits
            d.payload = {**d.payload, **edits}
        d.status = DraftStatus.APPROVED if approve else DraftStatus.REJECTED
        d.reviewed_by = reviewer
        self._log(reviewer, "draft_approved" if approve else "draft_rejected", d.patient_id,
                  draft_id=draft_id, edited=bool(edits))
        return d

    def review_queue(self) -> list[Draft]:
        return [d for d in self.drafts.values() if d.status == DraftStatus.PENDING_REVIEW]

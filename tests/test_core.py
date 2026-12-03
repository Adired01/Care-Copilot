import json
from pathlib import Path

import pytest

from carecopilot.models import DraftStatus, FieldStatus, NeedsInfo
from carecopilot.normalize import norm_date, norm_phone
from carecopilot.platform import Platform
from carecopilot.scribe import Extracted, GroundingValidator, RuleExtractor, run_scribe

CALLS = {c["id"]: c for c in json.loads((Path(__file__).parent.parent / "data" / "synthetic_calls.json").read_text())}


def test_normalizers():
    assert norm_date("March 14, 1958") == "1958-03-14"
    assert norm_date("June 3rd, 1990") == "1990-06-03"
    assert norm_date("11/20/1987") == "1987-11-20"
    assert norm_phone("360 555 0175") == "(360) 555-0175"
    assert norm_phone("12065550163") == "(206) 555-0163"


def test_grounding_drops_hallucinated_values():
    t = "Patient: My name is Linh Tran."
    items = [Extracted("first_name", "Linh", "My name is Linh Tran"),
             Extracted("dob", "1987-11-20", "born November 20, 1987")]  # not in transcript
    res = GroundingValidator().validate(t, items)
    assert [f.key for f in res.fields] == ["first_name"]
    assert [f.key for f in res.dropped] == ["dob"]


def test_scribe_ignores_coordinator_phone():
    res = run_scribe(CALLS["call_06"]["transcript"], RuleExtractor()).as_dict()
    assert res["phone"] == "(253) 555-0108"


def test_scribe_respects_negation_and_correction():
    r2 = run_scribe(CALLS["call_02"]["transcript"], RuleExtractor()).as_dict()
    assert "symptoms_mentioned" not in r2          # "No chest pain"
    r4 = run_scribe(CALLS["call_04"]["transcript"], RuleExtractor()).as_dict()
    assert r4["dob"] == "1972-05-09"               # corrected year wins


def test_agents_only_see_approved_fields_and_ask_for_gaps():
    p = Platform()
    p.ingest_conversation("p1", CALLS["call_04"]["transcript"])
    out = p.run_agent("p1", "referral_forms")
    assert isinstance(out, NeedsInfo)
    assert "needs" in out.pending_review           # extracted but not yet reviewed
    p.approve_all_pending("p1", "coord_1")
    out = p.run_agent("p1", "referral_forms")
    # housing + transportation partners need address and member ID, which the call never gave
    assert isinstance(out, NeedsInfo)
    assert {"address", "member_id"} <= set(out.missing)
    assert out.questions


def test_full_loop_with_human_approval():
    p = Platform()
    p.ingest_conversation("p1", CALLS["call_01"]["transcript"])
    p.approve_all_pending("p1", "coord_1")
    d = p.run_agent("p1", "referral_forms")
    assert not isinstance(d, NeedsInfo)
    partners = {f["partner"] for f in d.payload["forms"]}
    assert partners == {"Puget Rides Medical Transport", "Evergreen Community Food Pantry"}
    assert d.payload["forms"][0]["fields"]["first_name"] == "Maria"
    assert d.status == DraftStatus.PENDING_REVIEW and d in p.review_queue()
    p.review_draft(d.id, "coord_1", approve=True)
    assert p.review_queue() == []
    with pytest.raises(ValueError):
        p.review_draft(d.id, "coord_1", approve=True)
    actions = [e.action for e in p.audit]
    assert actions[-2:] == ["draft_created", "draft_approved"]


def test_symptoms_become_escalation_flags():
    p = Platform()
    p.ingest_conversation("p5", CALLS["call_05"]["transcript"])
    assert p.alerts and p.alerts[0]["patient_id"] == "p5"   # raised before any review
    p.approve_all_pending("p5", "coord_1")
    d = p.run_agent("p5", "needs_triage")
    assert d.flags and "Escalate to a clinician" in d.flags[0]


def test_conflicting_value_needs_re_review():
    p = Platform()
    p.ingest_conversation("p1", "Patient: My name is Linh Tran. My phone is (253) 555-0119.")
    p.approve_all_pending("p1", "c")
    p.ingest_conversation("p1", "Patient: New number, it's (253) 555-0200.")
    f = p.patients["p1"].fields["phone"]
    assert f.status == FieldStatus.PROPOSED and f.previous_value == "(253) 555-0119"


def test_rejecting_conflicting_update_restores_old_value():
    p = Platform()
    # 1. First call: the phone number gets extracted and approved
    p.ingest_conversation("p1", "Patient: My name is Linh Tran. My phone is (253) 555-0119.")
    p.approve_all_pending("p1", "c")
    # 2. Second call: a DIFFERENT number is proposed
    p.ingest_conversation("p1", "Patient: New number, it's (253) 555-0200.")
    # 3. The coordinator says the new number is wrong
    p.review_field("p1", "phone", "c", approve=False)
    # 4. Expected: the old approved number is back
    f = p.patients["p1"].fields["phone"]
    assert f.value == "(253) 555-0119"
    assert f.status == FieldStatus.APPROVED

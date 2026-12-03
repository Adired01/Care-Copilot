"""End-to-end walkthrough in the terminal:  python -m scripts.demo"""
import json
from pathlib import Path

from carecopilot.models import NeedsInfo
from carecopilot.platform import Platform

ROOT = Path(__file__).resolve().parent.parent
calls = {c["id"]: c for c in json.loads((ROOT / "data" / "synthetic_calls.json").read_text(encoding="utf-8"))}


def h(t):
    print(f"\n=== {t} " + "=" * max(0, 70 - len(t)))


p = Platform()
pid = "maria"

h("1. Coordinator call with a caregiver -> scribe proposes facts (with evidence)")
res = p.ingest_conversation(pid, calls["call_01"]["transcript"])
for f in res.fields:
    print(f"  {f.key:<18} {str(f.value):<40} <- \"{f.evidence[:60]}\"")

h("2. Agent tries to run BEFORE review -> refuses, asks for review")
out = p.run_agent(pid, "referral_forms")
print(f"  {type(out).__name__}: pending review = {out.pending_review}")

h("3. Coordinator reviews the facts with the patient and approves them")
print("  approved:", p.approve_all_pending(pid, reviewer="coord_jordan"))

h("4. Referral agent fills one form per partner from APPROVED facts only")
d = p.run_agent(pid, "referral_forms")
for form in d.payload["forms"]:
    print(f"  -> {form['partner']} (via {form['send_via']}): {form['fields']}")

h("5. Draft waits in the review queue; the human approves it and delivers it")
print("  queue:", [x.title for x in p.review_queue()])
p.review_draft(d.id, reviewer="coord_jordan", approve=True)
print("  queue after approval:", p.review_queue())

h("6. A patient with gaps: agent asks the coordinator instead of guessing")
p.ingest_conversation("darnell", calls["call_04"]["transcript"])
p.approve_all_pending("darnell", "coord_jordan")
gap = p.run_agent("darnell", "referral_forms")
assert isinstance(gap, NeedsInfo)
print("  missing:", gap.missing)
for q in gap.questions:
    print("  ask:", q)
p.provide_info("darnell", "address", "2100 3rd Ave (shelter mailing address)", "coord_jordan")
p.provide_info("darnell", "member_id", "WA55120981", "coord_jordan")
print("  after coordinator fills gaps ->", p.run_agent("darnell", "referral_forms").title)

h("7. Safety: reported symptoms become an escalation, never paperwork")
p.ingest_conversation("robert", calls["call_05"]["transcript"])
print("  alert raised on the call itself, before any review:", p.alerts[-1]["message"], p.alerts[-1]["symptoms"])
p.approve_all_pending("robert", "coord_jordan")
print("  flags:", p.run_agent("robert", "needs_triage").flags)

h("8. Audit trail")
for e in p.audit[-6:]:
    print(f"  {e.actor:<22} {e.action:<16} {e.patient_id:<8} {e.detail}")

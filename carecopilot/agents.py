"""Task agents.

Each agent declares the context fields it REQUIRES. Before running, the
platform checks them: if any are missing (or still awaiting human review),
the agent returns NeedsInfo with the exact questions to ask, instead of
guessing. Form filling is deterministic on purpose: when correctness
matters (a DOB on a referral), we copy approved values, we don't generate.

Agents never diagnose. Any reported symptom becomes an escalation flag.
"""
from __future__ import annotations

from typing import Any

from .models import Draft, NeedsInfo, PatientContext

QUESTIONS = {
    "first_name": "What is the patient's full legal name?",
    "last_name": "What is the patient's full legal name?",
    "dob": "Can you confirm the patient's date of birth?",
    "phone": "What's the best phone number to reach the patient?",
    "address": "What's the patient's current street address?",
    "city": "Which city does the patient live in?",
    "language": "What language does the patient prefer for calls?",
    "insurance": "What insurance does the patient have right now, if any?",
    "member_id": "What is the member ID on the patient's insurance card?",
    "needs": "What does the patient need help with (rides, food, housing, bills, caregiving, coverage)?",
}

# Community partner directory: which need each partner serves and which
# fields their intake form requires. (Fictional partners.)
PARTNERS: dict[str, dict[str, Any]] = {
    "transportation": {"name": "Puget Rides Medical Transport", "accepts": "fax",
                       "required": ["first_name", "last_name", "dob", "phone", "address", "city", "insurance", "member_id"]},
    "food": {"name": "Evergreen Community Food Pantry", "accepts": "email",
             "required": ["first_name", "last_name", "phone", "address", "city", "language"]},
    "housing": {"name": "Rainier Housing Assistance Network", "accepts": "portal",
                "required": ["first_name", "last_name", "dob", "phone", "city"]},
    "utilities": {"name": "Cascade Energy Assistance Program", "accepts": "email",
                  "required": ["first_name", "last_name", "phone", "address", "city"]},
    "caregiver_support": {"name": "Riverside Caregiver Respite Program", "accepts": "email",
                          "required": ["first_name", "last_name", "dob", "phone", "city", "caregiver_name"]},
    "behavioral_health": {"name": "Northshore Behavioral Health", "accepts": "fax",
                          "required": ["first_name", "last_name", "dob", "phone", "language", "insurance"]},
}


def escalation_flags(ctx: dict[str, Any]) -> list[str]:
    syms = ctx.get("symptoms_mentioned") or []
    if not syms:
        return []
    return [f"Patient reported: {', '.join(syms)}. Escalate to a clinician today. Do not handle as paperwork."]


class Agent:
    name: str = "agent"
    required: list[str] = []

    def requirements(self, ctx: dict[str, Any]) -> list[str]:
        return list(self.required)

    def check(self, patient: PatientContext) -> NeedsInfo | None:
        approved = patient.approved()
        need = self.requirements(approved)
        missing = [k for k in need if k not in approved and k not in patient.pending()]
        pending = [k for k in need if k not in approved and k in patient.pending()]
        if not missing and not pending:
            return None
        qs = list(dict.fromkeys(QUESTIONS.get(k, f"Please provide: {k}") for k in missing))
        return NeedsInfo(agent=self.name, patient_id=patient.patient_id, missing=missing,
                         pending_review=pending, questions=qs)

    def run(self, patient: PatientContext) -> Draft | NeedsInfo:
        if gap := self.check(patient):
            return gap
        ctx = patient.approved()
        return self.draft(patient.patient_id, ctx)

    def draft(self, pid: str, ctx: dict[str, Any]) -> Draft:  # pragma: no cover
        raise NotImplementedError


class ReferralAgent(Agent):
    """Fills one intake form per matched partner. Requirements depend on the needs."""
    name = "referral_forms"

    def requirements(self, ctx):
        req = ["needs"]
        for n in ctx.get("needs") or []:
            req += PARTNERS.get(n, {}).get("required", [])
        return list(dict.fromkeys(req))

    def draft(self, pid, ctx):
        forms = []
        for n in ctx["needs"]:
            p = PARTNERS.get(n)
            if not p:
                continue
            forms.append({"partner": p["name"], "send_via": p["accepts"], "reason": n.replace("_", " "),
                          "fields": {k: ctx[k] for k in p["required"]}})
        return Draft(agent=self.name, patient_id=pid, title=f"{len(forms)} referral form(s)",
                     payload={"forms": forms}, flags=escalation_flags(ctx))


class InsuranceAgent(Agent):
    name = "insurance_navigation"
    required = ["insurance", "city"]

    def draft(self, pid, ctx):
        ins = ctx["insurance"]
        steps = {
            "Uninsured": ["Screen for Apple Health eligibility (income, household size).",
                          "If over the income limit, compare plans on Washington Healthplanfinder.",
                          "Losing job coverage opens a special enrollment period, so check the deadline."],
            "Apple Health": ["Confirm coverage is active and when the renewal is due.",
                             "Help the patient complete any renewal notice before its deadline."],
        }.get(ins, ["Confirm the plan is active.", "Check benefits for the needs listed below (verify with plan)."])
        return Draft(agent=self.name, patient_id=pid, title=f"Coverage plan: {ins}",
                     payload={"coverage": ins, "member_id": ctx.get("member_id", "[needs: member ID]"),
                              "steps": steps,
                              "documents": ["Photo ID", "Proof of Washington address", "Household income"],
                              "needs_to_check": ctx.get("needs", [])},
                     flags=escalation_flags(ctx))


class TriageAgent(Agent):
    """Non-clinical social-needs triage. Ranks needs; escalates symptoms."""
    name = "needs_triage"
    required = ["needs"]
    URGENT = {"housing": "this week", "utilities": "this week", "behavioral_health": "this week",
              "caregiver_support": "this week", "food": "this week"}

    def draft(self, pid, ctx):
        ranked = [{"need": n, "urgency": self.URGENT.get(n, "routine")} for n in ctx["needs"]]
        ranked.sort(key=lambda r: r["urgency"] != "this week")
        flags = escalation_flags(ctx)
        return Draft(agent=self.name, patient_id=pid, title="Needs triage", payload={"ranked_needs": ranked},
                     flags=flags)


class FollowUpAgent(Agent):
    name = "follow_up"
    required = ["first_name", "phone", "language"]

    def draft(self, pid, ctx):
        interp = ctx["language"].lower() != "english"
        script = (f"Hi {ctx['first_name']}, this is your care coordinator checking in. "
                  "Do you have what you need for your next appointment, including a ride? "
                  "Is there anything I can help with before then?")
        return Draft(agent=self.name, patient_id=pid, title="Follow-up plan",
                     payload={"call": ctx["phone"], "interpreter": ctx["language"] if interp else None,
                              "schedule": ["Check-in call within 3 days", "Reminder 1 day before appointment",
                                           "Close-the-loop call 1 day after"],
                              "script": script},
                     flags=escalation_flags(ctx))


AGENTS: dict[str, Agent] = {a.name: a for a in [ReferralAgent(), InsuranceAgent(), TriageAgent(), FollowUpAgent()]}

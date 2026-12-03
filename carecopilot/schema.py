"""The patient-context schema: which fields exist and how to describe them
to an extractor (rule-based or LLM)."""

FIELD_SPECS: dict[str, str] = {
    "first_name": "Patient's first name",
    "last_name": "Patient's last name",
    "dob": "Patient's date of birth (YYYY-MM-DD). If corrected later in the call, use the corrected value.",
    "phone": "Best phone number to reach the patient",
    "address": "Street address (number and street only)",
    "city": "City in Washington State",
    "language": "Preferred language for calls",
    "insurance": "One of: Apple Health, Medicare, Medicare Advantage, Dual (Medicare + Apple Health), Commercial, Uninsured",
    "member_id": "Insurance member ID",
    "caregiver_name": "Name of the family caregiver, if one is involved",
    "needs": "List of non-clinical needs. Allowed: transportation, food, housing, utilities, caregiver_support, behavioral_health, insurance_enrollment",
    "symptoms_mentioned": "List of physical or mental symptoms the patient reports having (NOT ones they deny). Used only to escalate to a clinician.",
}

NEED_CATEGORIES = [
    "transportation", "food", "housing", "utilities",
    "caregiver_support", "behavioral_health", "insurance_enrollment",
]

LIST_FIELDS = {"needs", "symptoms_mentioned"}

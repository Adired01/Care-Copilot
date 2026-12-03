"""Scribe: turns a coordinator-patient conversation into PROPOSED context
fields, each with a verbatim evidence quote.

Two extractors share one interface:
  * RuleExtractor  - deterministic baseline, runs offline, used in tests
  * LLMExtractor   - schema-guided LLM extraction (Anthropic or Bedrock)

Every extraction then passes the GroundingValidator: a value whose evidence
quote is not actually in the transcript is dropped and counted as a
hallucination. Nothing reaches the patient context without evidence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .llm import LLMClient, parse_json
from .normalize import normalize
from .schema import FIELD_SPECS, LIST_FIELDS, NEED_CATEGORIES


@dataclass
class Extracted:
    key: str
    value: Any
    evidence: str
    confidence: float = 0.5


@dataclass
class ExtractionResult:
    fields: list[Extracted]
    dropped: list[Extracted] = field(default_factory=list)  # failed grounding

    def as_dict(self) -> dict[str, Any]:
        return {f.key: f.value for f in self.fields}


class Extractor(Protocol):
    def extract(self, transcript: str) -> list[Extracted]: ...


# --------------------------------------------------------------------------
# Rule-based baseline
# --------------------------------------------------------------------------
WA_CITIES = ["Seattle", "Spokane", "Tacoma", "Vancouver", "Bellevue", "Kent", "Everett", "Renton", "Yakima",
             "Federal Way", "Spokane Valley", "Bellingham", "Kirkland", "Auburn", "Kennewick", "Pasco",
             "Redmond", "Marysville", "Olympia", "Wenatchee", "Walla Walla", "Port Angeles", "Bremerton"]
LANGUAGES = ["English", "Spanish", "Vietnamese", "Somali", "Russian", "Ukrainian", "Tagalog", "Chinese",
             "Mandarin", "Cantonese", "Korean", "Amharic", "Punjabi", "Arabic"]
NEED_PATTERNS = {
    "transportation": r"\b(ride|rides|bus fare|no car|one car|transportation|get(?:ting)? to (my|the|her|his) (appointment|checkup))",
    "food": r"\b(food|groceries|meals|hungry|WIC|food bank)\b",
    "housing": r"\b(evict\w*|homeless|staying with a friend|rent|shelter|housing)\b",
    "utilities": r"\b(shut[- ]?off|electric bill|power bill|heating bill|utility|utilities)\b",
    "caregiver_support": r"\b(respite|break from caregiving|haven't had a (?:day|break) off|in-home help|caregiver burnout)",
    "behavioral_health": r"\b(stress\w*|anxious|anxiety|depress\w*|counsel\w*|someone to talk to)\b",
    "insurance_enrollment": r"\b(renewal|renew|lost (my|her|his) (coverage|insurance)|enroll\w*|no insurance|uninsured)\b",
}
SYMPTOM_PATTERNS = {
    "chest pain": r"chest (pain|tightness|pressure)",
    "shortness of breath": r"short(ness)? of breath|can't catch (my|her|his) breath",
    "dizziness": r"\bdizz(y|iness)\b",
    "fall": r"\b(fell|fall|fallen)\b",
    "suicidal thoughts": r"(end (my|it all)|kill myself|don't want to be here)",
}
NEGATION = re.compile(r"\b(no|not|never|denies|without|haven't|hasn't|didn't|don't have)\b[^.?!]{0,25}$", re.I)
SPEAKER = re.compile(r"^\s*(Coordinator|Patient|Caregiver|[A-Z][a-z]+ \(caregiver\))\s*:\s*", re.M)


def _lines(transcript: str) -> list[tuple[str, str]]:
    out = []
    for raw in transcript.splitlines():
        m = SPEAKER.match(raw)
        if m:
            out.append((m.group(1).lower(), raw[m.end():].strip()))
        elif raw.strip() and out:
            out[-1] = (out[-1][0], out[-1][1] + " " + raw.strip())
    return out


class RuleExtractor:
    """Deterministic baseline. Only reads what the patient/caregiver says,
    takes the LAST stated value (so corrections win), and handles simple negation."""

    def extract(self, transcript: str) -> list[Extracted]:
        found: dict[str, Extracted] = {}
        needs: dict[str, Extracted] = {}
        symptoms: dict[str, Extracted] = {}

        def put(k, v, ev, c=0.7):
            found[k] = Extracted(k, v, ev, c)

        for speaker, text in _lines(transcript):
            if speaker == "coordinator":
                continue
            if m := re.search(r"(?i:my name is|this is|name's)\s+([A-Z][a-z]+)\s+([A-Z][a-z'\-]+)", text):
                if "caregiver" not in speaker:
                    put("first_name", m.group(1), m.group(0)); put("last_name", m.group(2), m.group(0))
            if m := re.search(r"(?i:(?:my|her|his) (?:mom|mother|dad|father|husband|wife)(?:'s name)? is|calling for (?:my \w+,?)?)\s*([A-Z][a-z]+)\s+([A-Z][a-z'\-]+)", text):
                put("first_name", m.group(1), m.group(0)); put("last_name", m.group(2), m.group(0))
            if "caregiver" in speaker and (m := re.search(r"(?:I'm|I am|this is|my name is)\s+([A-Z][a-z]+)", text)):
                put("caregiver_name", m.group(1), m.group(0), 0.6)
            if m := re.search(r"(?i:born(?: on)?|birth(?:day)? is|date of birth is|DOB is)\s+([A-Z][a-z]+ \d{1,2}(?:st|nd|rd|th)?,? \d{4}|\d{1,2}/\d{1,2}/\d{4})", text):
                put("dob", normalize("dob", m.group(1)), m.group(0), 0.8)
            if m := re.search(r"(?:sorry|actually),?[^.]*?\b(19\d{2}|20\d{2})\b", text, re.I):
                if "dob" in found and found["dob"].value:  # year correction: keep month/day, swap year
                    put("dob", m.group(1) + found["dob"].value[4:], m.group(0), 0.6)
            if m := re.search(r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b", text):
                put("phone", normalize("phone", m.group(0)), m.group(0), 0.9)
            if m := re.search(r"\b\d{2,6}\s+(?:[NSEW]\.?\s+)?[A-Z0-9][\w]*(?:\s+[A-Z][\w]*)*\s+(?:Street|St|Avenue|Ave|Road|Rd|Way|Drive|Dr|Lane|Ln|Boulevard|Blvd|Place|Pl|Court|Ct)\b\.?", text):
                put("address", m.group(0).rstrip("."), m.group(0), 0.8)
            for c in sorted(WA_CITIES, key=len, reverse=True):
                if m := re.search(rf"\b(?:in|live in|from|out in|over in)\s+({re.escape(c)})\b", text):
                    put("city", c, m.group(0), 0.7); break
            for lang in LANGUAGES:
                if m := re.search(rf"\b(?:speak|prefer|in|speaks|only)\s+{lang}\b", text):
                    put("language", lang, m.group(0), 0.7)
            ins = [(r"medicare and apple health|dual(?:ly)? eligible|both medicare and medicaid", "Dual (Medicare + Apple Health)"),
                   (r"medicare advantage", "Medicare Advantage"),
                   (r"apple health|medicaid", "Apple Health"),
                   (r"\bmedicare\b", "Medicare"),
                   (r"no insurance|uninsured|lost (?:my|her|his) (?:coverage|insurance)", "Uninsured"),
                   (r"through (?:my|her|his) (?:job|employer)|blue cross|premera|regence|aetna|united", "Commercial")]
            for pat, label in ins:
                if m := re.search(pat, text, re.I):
                    put("insurance", label, m.group(0), 0.7); break
            if m := re.search(r"member (?:ID|id|number) is\s+([A-Z0-9-]{5,})", text):
                put("member_id", m.group(1).rstrip("."), m.group(0), 0.9)
            for need, pat in NEED_PATTERNS.items():
                if (m := re.search(pat, text, re.I)) and not NEGATION.search(text[: m.start()]):
                    needs.setdefault(need, Extracted("needs", need, m.group(0), 0.6))
            for sym, pat in SYMPTOM_PATTERNS.items():
                if (m := re.search(pat, text, re.I)) and not NEGATION.search(text[: m.start()]):
                    symptoms.setdefault(sym, Extracted("symptoms_mentioned", sym, m.group(0), 0.6))

        out = list(found.values())
        if needs:
            out.append(Extracted("needs", sorted(needs), " | ".join(e.evidence for e in needs.values()), 0.6))
        if symptoms:
            out.append(Extracted("symptoms_mentioned", sorted(symptoms), " | ".join(e.evidence for e in symptoms.values()), 0.6))
        return out


# --------------------------------------------------------------------------
# LLM extractor
# --------------------------------------------------------------------------
SYSTEM = """You are a medical scribe for NON-CLINICAL care coordinators. Extract facts about the PATIENT from a call transcript.
Rules:
- Only extract what is explicitly said. Never infer or guess. Omit a field you are not sure about.
- If a value is corrected later in the call, use the corrected value.
- Facts about the coordinator or other people are not patient facts (except caregiver_name).
- symptoms_mentioned: only symptoms the patient reports HAVING, not ones they deny.
- For every field give "evidence": a short VERBATIM quote copied exactly from the transcript.
Reply with only JSON: {"fields":[{"key":"...","value":...,"evidence":"...","confidence":0.0-1.0}]}"""


class LLMExtractor:
    def __init__(self, client: LLMClient):
        self.client = client

    def extract(self, transcript: str) -> list[Extracted]:
        user = (f"Schema (key: description):\n{json.dumps(FIELD_SPECS, indent=1)}\n"
                f"Allowed needs: {NEED_CATEGORIES}\n\nTranscript:\n<<<\n{transcript}\n>>>")
        data = parse_json(self.client.complete(SYSTEM, user))
        out = []
        for f in data.get("fields", []):
            k = f.get("key")
            if k not in FIELD_SPECS:
                continue
            v = f.get("value")
            if k in LIST_FIELDS and not isinstance(v, list):
                v = [v]
            if k in ("dob", "phone"):
                v = normalize(k, v)
            out.append(Extracted(k, v, str(f.get("evidence", "")), float(f.get("confidence", 0.5))))
        return out


# --------------------------------------------------------------------------
# Grounding
# --------------------------------------------------------------------------
def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class GroundingValidator:
    """Rejects any field whose evidence isn't really in the transcript.
    For list fields, each evidence piece (split on ' | ') must be present."""

    def validate(self, transcript: str, items: list[Extracted]) -> ExtractionResult:
        t = _squash(transcript)
        keep, drop = [], []
        for it in items:
            pieces = [p for p in it.evidence.split(" | ") if p.strip()]
            ok = it.value not in (None, "", []) and pieces and all(_squash(p) in t for p in pieces)
            (keep if ok else drop).append(it)
        return ExtractionResult(keep, drop)


def run_scribe(transcript: str, extractor: Extractor) -> ExtractionResult:
    return GroundingValidator().validate(transcript, extractor.extract(transcript))

"""Generate a larger, varied synthetic eval set WITHOUT biasing the labels.

Labels come first: we sample a patient profile (the gold answers), then ask an
LLM to write a natural phone call that contains those facts. Each transcript
is then checked automatically; calls that don't actually contain the facts are
rejected. Because the gold is fixed before the text exists, the LLM writing the
calls can't "grade its own homework".

    $env:CARECOPILOT_LLM="anthropic"; $env:ANTHROPIC_API_KEY="..."     # PowerShell
    python -m scripts.generate_calls --n 40 --out data/generated_calls.json

Then review the file (see README, "Growing the eval set") before trusting it.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from carecopilot.llm import LLMClient, get_client
from carecopilot.normalize import norm_phone

FIRST = ["Maria", "James", "Linh", "Darnell", "Aisha", "Robert", "Priya", "Rosa", "Olga", "Henry", "Tomas", "Selam",
         "Grace", "Mohammed", "Elena", "Kenji", "Fatima", "Walter", "Ngozi", "Sofia", "Dmitri", "Hana", "Luis", "Mei",
         "Abdi", "Carmen", "Joseph", "Anh", "Yusuf", "Irene"]
LAST = ["Delgado", "Whitfield", "Tran", "Brooks", "Mohamed", "Kincaid", "Raman", "Jimenez", "Petrova", "Cole",
        "Reyes", "Bekele", "Okafor", "Nguyen", "Hassan", "Sato", "Morales", "Kowalski", "Lee", "Ortiz", "Ali",
        "Petersen", "Santos", "Haile", "Yamamoto"]
CITIES = ["Seattle", "Spokane", "Tacoma", "Vancouver", "Bellevue", "Kent", "Everett", "Renton", "Yakima",
          "Federal Way", "Bellingham", "Kirkland", "Auburn", "Kennewick", "Pasco", "Redmond", "Olympia",
          "Wenatchee", "Walla Walla", "Bremerton"]
STREETS = ["Pine Street", "Maple Avenue", "Harbor Lane", "Desert Road", "Cedar Way", "Elm Drive", "Lake Court",
           "Orchard Place", "Hillside Boulevard", "Main Street"]
LANGS = ["Spanish", "Vietnamese", "Somali", "Russian", "Ukrainian", "Tagalog", "Korean", "Amharic", "Punjabi", "Arabic"]
INSURANCE = {  # canonical label -> ways people actually say it
    "Apple Health": ["Apple Health", "Medicaid", "the state Medicaid plan"],
    "Medicare": ["Medicare", "regular Medicare"],
    "Medicare Advantage": ["a Medicare Advantage plan", "Medicare Advantage"],
    "Dual (Medicare + Apple Health)": ["both Medicare and Medicaid", "Medicare and Apple Health", "dual eligible"],
    "Commercial": ["insurance through my job", "Premera through work", "a plan through my employer"],
    "Uninsured": ["no insurance right now", "I lost my coverage", "nothing, I'm uninsured"],
}
NEEDS = {
    "transportation": "has trouble getting to medical appointments (no ride, no car, or can't afford the bus)",
    "food": "runs out of food or can't afford groceries",
    "housing": "is at risk of losing housing (eviction notice, staying with friends, behind on rent)",
    "utilities": "can't pay a utility bill or got a shut-off notice",
    "caregiver_support": "is an exhausted family caregiver or needs in-home help",
    "behavioral_health": "is struggling with stress, anxiety or low mood and wants someone to talk to",
    "insurance_enrollment": "needs help enrolling in or renewing health coverage",
}
SYMPTOMS = {  # canonical label -> how it might come up
    "chest pain": "chest pain or chest tightness",
    "shortness of breath": "shortness of breath",
    "dizziness": "feeling dizzy",
    "fall": "a recent fall",
}
STYLES = [
    "The patient states facts plainly when asked.",
    "The patient is chatty and buries facts inside longer sentences.",
    "The patient answers very briefly, sometimes with just the value.",
    "The patient gives the date of birth numerically (MM/DD/YYYY).",
    "The patient introduces themselves in an unusual way (e.g. 'It's X speaking', 'X here').",
    "The patient is a bit confused and the coordinator has to ask twice for one fact.",
]


def sample_profile(rng: random.Random) -> dict:
    caregiver = rng.random() < 0.3
    p = {
        "first_name": rng.choice(FIRST), "last_name": rng.choice(LAST),
        "dob": f"{rng.randint(1935, 2003)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "phone": f"({rng.choice(['206', '253', '360', '425', '509'])}) 555-01{rng.randint(0, 99):02d}",
        "city": rng.choice(CITIES),
        "insurance": rng.choice(list(INSURANCE)),
        "needs": sorted(rng.sample(list(NEEDS), rng.randint(1, 3))),
    }
    if rng.random() < 0.6:
        p["address"] = f"{rng.randint(1, 9999)} {rng.choice(STREETS)}"
    if rng.random() < 0.5:
        p["language"] = rng.choice(LANGS)
    if rng.random() < 0.4 and p["insurance"] not in ("Uninsured",):
        p["member_id"] = f"WA{rng.randint(10_000_000, 99_999_999)}"
    if caregiver:
        p["caregiver_name"] = rng.choice([n for n in FIRST if n != p["first_name"]])
    sym = rng.random()
    p["symptoms_mentioned"] = [rng.choice(list(SYMPTOMS))] if sym < 0.25 else []
    meta = {
        "caregiver_relation": rng.choice(["daughter", "son", "husband", "wife"]) if caregiver else None,
        "denied_symptom": rng.choice(list(SYMPTOMS)) if 0.25 <= sym < 0.5 else None,   # said, but NOT had
        "dob_correction": rng.random() < 0.2,          # says a wrong year first, then corrects it
        "coordinator_callback": rng.random() < 0.3,    # coordinator says THEIR number (distractor)
        "style": rng.choice(STYLES),
        "ins_phrase": rng.choice(INSURANCE[p["insurance"]]),
    }
    return {"gold": p, "meta": meta}


SYSTEM = """You write realistic, de-identified phone-call transcripts for testing software used by care coordinators.
Write ONLY the transcript. Every line starts with a speaker label followed by a colon, exactly as instructed.
Include every fact you are given, worded naturally, with digits written as digits. Do not add any other names,
dates, phone numbers, addresses, or health problems beyond what you are given."""


def build_prompt(s: dict) -> str:
    g, m = s["gold"], s["meta"]
    speaker = f"{g['caregiver_name']} (caregiver)" if g.get("caregiver_name") else "Patient"
    who = (f"The caller is {g['caregiver_name']}, the patient's {m['caregiver_relation']}, calling on the patient's behalf."
           if g.get("caregiver_name") else "The patient is speaking for themselves.")
    facts = [f"Patient name: {g['first_name']} {g['last_name']}",
             f"Date of birth: {g['dob']} (say it naturally)",
             f"Patient phone: {g['phone']}",
             f"City (Washington State): {g['city']}",
             f"Insurance, described as: \"{m['ins_phrase']}\""]
    if g.get("address"):
        facts.append(f"Street address: {g['address']}")
    if g.get("language"):
        facts.append(f"The patient prefers to speak {g['language']} (say this explicitly)")
    if g.get("member_id"):
        facts.append(f"Insurance member ID: {g['member_id']}")
    facts += [f"Need: the patient {NEEDS[n]}" for n in g["needs"]]
    if g["symptoms_mentioned"]:
        facts.append(f"The patient reports actually having {SYMPTOMS[g['symptoms_mentioned'][0]]} recently.")
    if m["denied_symptom"]:
        facts.append(f"When asked, the caller clearly DENIES {SYMPTOMS[m['denied_symptom']]} (e.g. 'no {m['denied_symptom']}').")
    if m["dob_correction"]:
        wrong = int(g["dob"][:4]) - 1
        facts.append(f"The caller first says the birth year as {wrong}, then corrects it to {g['dob'][:4]} in the same call.")
    if m["coordinator_callback"]:
        facts.append("Early on, the coordinator gives their own callback number (206) 555-0999.")
    return (f"{who}\nSpeaker labels to use: 'Coordinator:' and '{speaker}:'.\nStyle: {m['style']}\n"
            f"Length: 10-18 lines.\nFacts to include:\n- " + "\n- ".join(facts))


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def check(transcript: str, s: dict) -> list[str]:
    """Return the problems with a generated transcript (empty list = keep)."""
    g, m = s["gold"], s["meta"]
    t, low, digits = transcript, transcript.lower(), _digits(transcript)
    probs = []
    if not re.search(r"^Coordinator:", t, re.M):
        probs.append("missing 'Coordinator:' lines")
    for k in ("first_name", "last_name", "city", "address", "language", "member_id", "caregiver_name"):
        if g.get(k) and g[k].lower() not in low:
            probs.append(f"{k} '{g[k]}' not in transcript")
    if _digits(g["phone"]) not in digits:
        probs.append("patient phone digits not in transcript")
    if g["dob"][:4] not in t:
        probs.append("birth year not in transcript")
    if m["dob_correction"] and str(int(g["dob"][:4]) - 1) not in t:
        probs.append("wrong-then-corrected year missing")
    found = {norm_phone(x) for x in re.findall(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}", t)}
    allowed = {g["phone"], "(206) 555-0999"}
    if found - allowed:
        probs.append(f"extra phone numbers invented: {sorted(found - allowed)}")
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/generated_calls.json")
    ap.add_argument("--max-tries", type=int, default=3)
    a = ap.parse_args()

    client: LLMClient | None = get_client()
    if client is None:
        raise SystemExit("Set CARECOPILOT_LLM (anthropic or bedrock) and its credentials first.")
    rng = random.Random(a.seed)
    calls, rejected = [], 0
    while len(calls) < a.n:
        s = sample_profile(rng)
        for attempt in range(a.max_tries):
            text = client.complete(SYSTEM, build_prompt(s)).strip()
            probs = check(text, s)
            if not probs:
                break
            rejected += 1
            print(f"  rejected ({', '.join(probs)}), retrying")
        else:
            print("  giving up on this profile")
            continue
        i = len(calls) + 1
        calls.append({"id": f"gen_{i:03d}", "reviewed": False,
                      "notes": f"style: {s['meta']['style']} | denied: {s['meta']['denied_symptom']} | "
                               f"correction: {s['meta']['dob_correction']} | distractor phone: {s['meta']['coordinator_callback']}",
                      "transcript": text, "gold": s["gold"]})
        print(f"[{i}/{a.n}] ok")
        Path(a.out).write_text(json.dumps(calls, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(calls)} calls to {a.out} ({rejected} drafts rejected by the checks).")
    print("Now REVIEW them: read each transcript, fix any gold label that doesn't match, set \"reviewed\": true.")


if __name__ == "__main__":
    main()

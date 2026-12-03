# Care Copilot

**Human-in-the-loop AI agents for non-clinical care coordination.**

Most of a patient's time in healthcare is not spent on diagnosis. It goes to scheduling follow-ups, working out coverage, finding a ride and filling in referral forms. Care coordinators carry that load. This project is a working proof of concept of a platform that gives them a set of AI agents for the busy work, while **a human always approves and delivers the last mile**.

It runs end to end offline on synthetic data, and it can swap in an LLM (Anthropic API or AWS Bedrock) with one environment variable.

---

## Architecture

```mermaid
flowchart LR
    A[Coordinator call<br/>transcript] --> S[Scribe<br/>extract + evidence]
    S --> G{Grounding<br/>check}
    G -- quote not in transcript --> X[Dropped<br/>counted as hallucination]
    G -- grounded --> P[PROPOSED fields]
    S -- symptom reported --> AL[[Escalation alert<br/>to clinician, immediately]]
    E[EHR / flat-file import] --> C
    P --> R1{{Coordinator reviews<br/>facts with patient}}
    R1 --> C[(Patient context<br/>APPROVED facts only)]
    C --> AG[Task agents<br/>referral · insurance · triage · follow-up]
    AG -- missing or unreviewed field --> N[NeedsInfo<br/>exact questions to ask]
    N --> R1
    AG --> D[Draft]
    D --> R2{{Coordinator approves<br/>or edits}}
    R2 --> OUT[Human delivers to patient<br/>or partner]
    C & AG & R1 & R2 -.-> AU[(Audit log)]
```

| Piece | What it does | File |
|---|---|---|
| **Patient context** | Each fact carries its source (scribe, EHR or coordinator), a verbatim evidence quote, a confidence and a review status. **Agents can only read approved facts.** | `carecopilot/models.py` |
| **Scribe** | Pulls schema fields from a call. Uses a rule-based baseline (offline) or an LLM. Ignores what the coordinator says, uses the latest value when a fact is corrected mid-call, and handles negation ("no chest pain"). | `carecopilot/scribe.py` |
| **Grounding validator** | Every extracted value must quote evidence that really appears in the transcript, or it is dropped. | `carecopilot/scribe.py` |
| **Agents** | Each one declares the fields it needs. If a field is missing or not yet reviewed, the agent returns `NeedsInfo` with the questions to ask instead of guessing. | `carecopilot/agents.py` |
| **Platform** | Routes tasks, enforces both review steps, raises safety alerts and keeps the audit log. A conflicting new value never overwrites an approved fact: it goes back for review. | `carecopilot/platform.py` |
| **API** | FastAPI service for all of the above. | `carecopilot/api.py` |
| **Eval harness** | Field-level precision, recall and F1, safety recall, hallucination rate, and an error table for analysis. Logs to MLflow when it's installed. | `evals/run_eval.py` |

## Design decisions

1. **The LLM handles language; code handles correctness.** Extraction from messy conversation is where an LLM earns its keep. Filling a date of birth into a referral form is not. Forms copy approved values deterministically, so a referral can't contain a made-up member ID.
2. **Agents ask instead of guessing.** Every agent declares what it needs. Missing data turns into a specific question for the coordinator, and the answer goes straight into the approved context.
3. **Safety doesn't wait for paperwork.** A reported symptom raises an escalation alert the moment the scribe sees it, before anyone reviews anything. Agents never diagnose.
4. **Two human checkpoints.** One for facts (the coordinator confirms them with the patient) and one for actions (the coordinator approves the draft). This matches state rules that restrict AI talking to patients directly.
5. **Provenance on everything.** Every fact shows where it came from and who approved it, and every action is in the audit log. That makes errors traceable and compliance reviews straightforward.

## Evaluation

Calls are scored field by field against hand-labelled synthetic transcripts. Values must match exactly after normalization: dates become YYYY-MM-DD, phone numbers get one format, and lists are compared item by item.

| Set | Calls | Micro P / R / F1 | Symptom recall (safety) | Hallucinated (dropped) | Calls fully correct |
|---|---:|---|---:|---:|---:|
| Dev (rules were tuned on it) | 8 | 1.00 / 0.99 / 0.99 | 1.00 | 0% | 88% |
| **Held-out (run once, not tuned)** | 4 | **1.00 / 0.80 / 0.89** | **1.00** | 0% | **25%** |

**What this shows:** the rule baseline is precise but brittle. On the dev set it looks nearly perfect because it was built on those calls. On new phrasings ("It's Olga Petrova speaking", a bare date with no "born", a one-digit house number) recall drops to 0.80. That gap is the case for the LLM extractor, and the harness is how you'd prove it closes the gap without adding hallucinations: compare `--extractor llm` against these same numbers. Full error tables are in `evals/results/`.

### Growing the eval set (without biasing the labels)
`scripts/generate_calls.py` produces a larger, varied set. **The labels are fixed before the text exists:** it samples a patient profile (the gold answers), with denied symptoms, mid-call corrections, caregiver callers and a coordinator "distractor" phone number mixed in, then asks an LLM to write a natural call containing those facts. Automatic checks reject any call that's missing a fact or invents an extra phone number. Every call is saved with `"reviewed": false` and read by a person before it counts.

```bash
python -m scripts.generate_calls --n 40 --out data/generated_calls.json
# read each call, fix any label, set "reviewed": true
python -m evals.run_eval --data data/generated_calls.json --out evals/results/generated --only-reviewed
```
If you use the same model family to generate calls and to extract from them, extraction scores can come out optimistic. Generating with one model and extracting with another is a cheap way to reduce that.

What I'd add next: a larger labelled set built from coordinator corrections in production (every edit in the review queue is a free label), confidence calibration, per-language breakdowns, and a regression gate in CI that blocks a prompt or model change if safety recall drops.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.demo            # end-to-end walkthrough in the terminal
pytest -q                         # tests
python -m evals.run_eval          # rule-based extraction eval
python -m evals.run_eval --data data/heldout_calls.json --out evals/results/heldout

# LLM extractor (optional)
export CARECOPILOT_LLM=anthropic ANTHROPIC_API_KEY=...        # or:
export CARECOPILOT_LLM=bedrock CARECOPILOT_BEDROCK_MODEL_ID=... AWS_REGION=us-west-2
python -m evals.run_eval --extractor llm

uvicorn carecopilot.api:app --reload   # then open http://localhost:8000/docs
```

## Production path

- **Storage:** move from in-memory to Postgres, with row-level security per care site and field-level encryption for sensitive personal data.
- **AWS:** run on HIPAA-eligible services under a BAA. Bedrock for the LLM, ECS or Lambda behind API Gateway, S3 for transcripts with KMS encryption, CloudTrail alongside the app's audit log.
- **Integration:** keep supporting flat files (CSV exports, partner forms sent by fax or email) while EHR integration catches up. Then start with read-only FHIR resources (Patient, Appointment, Coverage).
- **Agents:** store the partner directory and agent configs per site so each new state is a config change, not a code change. Track referrals until the partner confirms the service was delivered.

## Data

All patients, phone numbers and partner organizations are **synthetic and made up**. No real patient data was used.

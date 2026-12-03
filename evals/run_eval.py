"""Field-level extraction eval for the scribe.

    python -m evals.run_eval                      # rule-based baseline (offline)
    CARECOPILOT_LLM=anthropic python -m evals.run_eval --extractor llm

Metrics
  * per-field precision / recall / F1 with exact match AFTER normalization
    (a wrong value counts as one FP and one FN)
  * list fields (needs, symptoms) are scored per element
  * safety recall: did we catch every reported symptom? (missing one = escalation missed)
  * ungrounded rate: share of extracted fields dropped because their evidence
    wasn't in the transcript (hallucination guard)
  * document exact match: every field on the call correct
Logs to MLflow when it is installed.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from carecopilot.normalize import normalize
from carecopilot.schema import FIELD_SPECS, LIST_FIELDS
from carecopilot.scribe import LLMExtractor, RuleExtractor, run_scribe

ROOT = Path(__file__).resolve().parent.parent


def score_doc(pred: dict, gold: dict, counts: dict) -> bool:
    perfect = True
    for key in FIELD_SPECS:
        g, p = gold.get(key), pred.get(key)
        c = counts[key]
        if key in LIST_FIELDS:
            gs, ps = set(normalize(key, g or [])), set(normalize(key, p or []))
            c["tp"] += len(gs & ps); c["fp"] += len(ps - gs); c["fn"] += len(gs - ps)
            perfect &= gs == ps
            continue
        g, p = normalize(key, g), normalize(key, p)
        if g is None and p is None:
            continue
        if g == p:
            c["tp"] += 1
        else:
            perfect = False
            if p is not None:
                c["fp"] += 1
            if g is not None:
                c["fn"] += 1
    return perfect


def prf(c: dict) -> tuple[float, float, float]:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 1.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(extractor, calls: list[dict]) -> dict:
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    perfect, kept, dropped, errors = 0, 0, 0, []
    for call in calls:
        res = run_scribe(call["transcript"], extractor)
        kept += len(res.fields); dropped += len(res.dropped)
        pred = res.as_dict()
        if score_doc(pred, call["gold"], counts):
            perfect += 1
        for key in FIELD_SPECS:
            g, p = call["gold"].get(key), pred.get(key)
            if key in LIST_FIELDS:
                g, p = normalize(key, g or []), normalize(key, p or [])
            else:
                g, p = normalize(key, g), normalize(key, p)
            if g != p:
                errors.append({"call": call["id"], "field": key, "gold": g, "pred": p})
    per_field = {k: dict(zip(("precision", "recall", "f1"), prf(counts[k])), **counts[k]) for k in FIELD_SPECS}
    total = {"tp": sum(c["tp"] for c in counts.values()), "fp": sum(c["fp"] for c in counts.values()),
             "fn": sum(c["fn"] for c in counts.values())}
    p, r, f = prf(total)
    return {
        "n_calls": len(calls),
        "micro": {"precision": p, "recall": r, "f1": f},
        "safety_symptom_recall": per_field["symptoms_mentioned"]["recall"],
        "ungrounded_rate": dropped / (kept + dropped) if kept + dropped else 0.0,
        "doc_exact_match": perfect / len(calls),
        "per_field": per_field,
        "errors": errors,
    }


def to_markdown(rep: dict, name: str) -> str:
    m = rep["micro"]
    lines = [f"# Scribe extraction eval: `{name}`", "",
             f"{rep['n_calls']} synthetic calls · micro P/R/F1 **{m['precision']:.2f} / {m['recall']:.2f} / {m['f1']:.2f}** · "
             f"symptom recall (safety) **{rep['safety_symptom_recall']:.2f}** · ungrounded rate **{rep['ungrounded_rate']:.2f}** · "
             f"calls fully correct **{rep['doc_exact_match']:.0%}**", "",
             "| Field | Precision | Recall | F1 | TP | FP | FN |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in rep["per_field"].items():
        lines.append(f"| {k} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['tp']} | {v['fp']} | {v['fn']} |")
    lines += ["", "## Errors (for error analysis)", "", "| Call | Field | Gold | Predicted |", "|---|---|---|---|"]
    lines += [f"| {e['call']} | {e['field']} | {e['gold']} | {e['pred']} |" for e in rep["errors"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["rule", "llm"], default="rule")
    ap.add_argument("--data", default=str(ROOT / "data" / "synthetic_calls.json"))
    ap.add_argument("--out", default=str(ROOT / "evals" / "results"))
    ap.add_argument("--only-reviewed", action="store_true",
                    help="skip calls marked \"reviewed\": false (for generated sets)")
    a = ap.parse_args()

    if a.extractor == "llm":
        from carecopilot.llm import get_client
        client = get_client()
        if client is None:
            raise SystemExit("Set CARECOPILOT_LLM=anthropic or bedrock to evaluate the LLM extractor.")
        ex = LLMExtractor(client)
    else:
        ex = RuleExtractor()

    calls = json.loads(Path(a.data).read_text(encoding="utf-8"))
    if a.only_reviewed:
        calls = [c for c in calls if c.get("reviewed", True)]
        if not calls:
            raise SystemExit("No reviewed calls yet: set \"reviewed\": true on the ones you've checked.")
    rep = evaluate(ex, calls)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.extractor}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / f"{a.extractor}.md").write_text(to_markdown(rep, a.extractor), encoding="utf-8")
    print(to_markdown(rep, a.extractor))

    try:
        import mlflow
        with mlflow.start_run(run_name=f"scribe-{a.extractor}"):
            mlflow.log_param("extractor", a.extractor)
            mlflow.log_metrics({"micro_f1": rep["micro"]["f1"], "symptom_recall": rep["safety_symptom_recall"],
                                "ungrounded_rate": rep["ungrounded_rate"], "doc_exact_match": rep["doc_exact_match"]})
            mlflow.log_artifact(str(out / f"{a.extractor}.md"))
    except ImportError:
        pass


if __name__ == "__main__":
    main()

"""Sanity check two held-out VIT recordings; not a generalization score."""

import json
from pathlib import Path

from app.data import get_spec, sample_view
from app.workflow import run_analysis


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "taper_case_evaluation.json"
EXPECTED = {"case-d": "normal", "case-e": "anomaly"}


def evaluate() -> dict:
    cases = []
    for sample_id, expected in EXPECTED.items():
        spec = get_spec(sample_id)
        result = run_analysis(sample_id, spec.default_question)
        view = sample_view(spec)
        report = result.get("report") or {}
        claims = report.get("possible_causes", []) + report.get("recommended_checks", [])
        evidence_ids = {entry["chunk_id"] for entry in result.get("evidence", [])}
        citations_valid = all(
            bool(claim.get("evidence_ids")) and set(claim["evidence_ids"]) <= evidence_ids
            for claim in claims
        )
        provenance_valid = result.get("source", {}).get("values_sha256") == view["values_sha256"]
        passed = (result["run_status"] == "completed" and report.get("status") == expected
                  and citations_valid and provenance_valid)
        cases.append({
            "sample_id": sample_id,
            "analysis_id": result["analysis_id"],
            "expected_status": expected,
            "actual_status": report.get("status"),
            "rms_g": result["detection"]["rms"] if result.get("detection") else None,
            "source": result.get("source"),
            "citations_valid": citations_valid,
            "provenance_valid": provenance_valid,
            "pass": passed,
            "claims_for_human_review": claims,
            "evidence_for_human_review": result.get("evidence", []),
        })
    return {
        "scope": "1100 rpm, x-axis, first one-second window in each of two held-out trial-2 files",
        "method": "healthy trial 1 whole-second windows define median baseline and 1.1x maximum threshold",
        "automatic_pass": all(case["pass"] for case in cases),
        "semantic_review": "pending_independent_engineer_review",
        "cases": cases,
    }


def main() -> None:
    result = evaluate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for case in result["cases"]:
        print(case["sample_id"], case["pass"], case["actual_status"])
    print("automatic_pass", result["automatic_pass"], OUT)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

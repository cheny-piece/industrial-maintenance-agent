"""Sanity check two held-out VIT recordings; not a generalization score."""

import argparse
import json
import math
from pathlib import Path

from app.data import get_spec, sample_view
from app.retrieval import evidence_hash_valid
from app.storage import connect
from app.workflow import DIAGNOSTIC_LIMITATION, run_analysis


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "taper_case_evaluation.json"
EXPECTED = {"case-d": "normal", "case-e": "anomaly"}


def latest_records() -> dict:
    with connect() as conn:
        rows = conn.execute("""SELECT analyses.payload, reviews.decision, reviews.note, reviews.reviewed_at
                               FROM analyses LEFT JOIN reviews USING (analysis_id)
                               ORDER BY analyses.created_at DESC""").fetchall()
    found = {}
    for row in rows:
        item = json.loads(row["payload"])
        sample_id = item.get("sample_id")
        if sample_id in EXPECTED and sample_id not in found:
            item["review"] = ({"decision": row["decision"], "note": row["note"], "reviewed_at": row["reviewed_at"]}
                              if row["decision"] else None)
            found[sample_id] = item
    return found


def evaluate(records: dict) -> dict:
    cases = []
    for sample_id, expected in EXPECTED.items():
        spec = get_spec(sample_id)
        result = records.get(sample_id)
        if result is None:
            cases.append({"sample_id": sample_id, "pass": False, "reason": "missing_analysis"})
            continue
        view = sample_view(spec)
        report = result.get("report") or {}
        claims = report.get("possible_causes", []) + report.get("recommended_checks", [])
        evidence_ids = {entry["chunk_id"] for entry in result.get("evidence", [])}
        evidence_integrity_valid = all(evidence_hash_valid(entry) for entry in result.get("evidence", []))
        citations_valid = (expected == "normal" or bool(claims)) and all(
            bool(claim.get("evidence_ids")) and set(claim["evidence_ids"]) <= evidence_ids
            for claim in claims
        )
        source = result.get("source") or {}
        provenance_valid = all(source.get(key) == view[key] for key in (
            "source_name", "source_url", "source_md5", "source_file_id", "values_sha256", "sample_rate_hz",
            "channel", "window_index", "rpm",
        ))
        saved_detection = result.get("detection") or {}
        expected_detection = view["detection"]
        detection_valid = all(
            math.isclose(saved_detection.get(key), expected_detection[key], rel_tol=1e-9, abs_tol=1e-12)
            if isinstance(expected_detection[key], float) and isinstance(saved_detection.get(key), (int, float))
            else saved_detection.get(key) == expected_detection[key]
            for key in expected_detection
        )
        diagnostic_boundary_valid = expected == "normal" or DIAGNOSTIC_LIMITATION in report.get("limitations", [])
        passed = (result["run_status"] == "completed" and report.get("status") == expected
                  and citations_valid and evidence_integrity_valid and provenance_valid and detection_valid
                  and diagnostic_boundary_valid)
        cases.append({
            "sample_id": sample_id,
            "analysis_id": result["analysis_id"],
            "expected_status": expected,
            "actual_status": report.get("status"),
            "run_status": result.get("run_status"),
            "error_code": result.get("error_code"),
            "rms_g": result["detection"]["rms"] if result.get("detection") else None,
            "source": result.get("source"),
            "citations_valid": citations_valid,
            "evidence_integrity_valid": evidence_integrity_valid,
            "provenance_valid": provenance_valid,
            "detection_valid": detection_valid,
            "diagnostic_boundary_valid": diagnostic_boundary_valid,
            "review_record": result.get("review"),
            "pass": passed,
            "claims_for_human_review": claims,
            "evidence_for_human_review": result.get("evidence", []),
        })
    reviewed = sum(bool(case.get("review_record") and (case["review_record"].get("note") or "").strip()) for case in cases)
    return {
        "scope": "1100 rpm, x-axis, first one-second window in each of two held-out trial-2 files",
        "method": "healthy trial 1 whole-second windows define median baseline and 1.1x maximum threshold",
        "automatic_pass": all(case["pass"] for case in cases),
        "review_note_coverage": f"{reviewed}/{len(EXPECTED)}",
        "semantic_review": "pending_independent_engineer_review",
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="run fresh analyses; case-e calls DeepSeek")
    args = parser.parse_args()
    if args.live:
        for sample_id in EXPECTED:
            run_analysis(sample_id, get_spec(sample_id).default_question)
    result = evaluate(latest_records())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for case in result["cases"]:
        print(case["sample_id"], case["pass"], case["actual_status"])
    print("automatic_pass", result["automatic_pass"], "review_notes", result["review_note_coverage"], OUT)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Evaluate the three fixed demo cases from saved analyses.

Use --live to create fresh analyses first (case-b calls DeepSeek and incurs cost).
Semantic citation review remains a human step; this script exports claims and evidence.
"""

import argparse
import json
import math
from pathlib import Path

from app.data import get_spec, sample_view
from app.retrieval import evidence_hash_valid, evidence_source_valid, search_vibration
from app.storage import connect
from app.workflow import run_analysis


EXPECTED = {"case-a": "normal", "case-b": "anomaly", "case-c": "insufficient_evidence"}
OUT = Path(__file__).resolve().parents[1] / "logs" / "evaluation.json"


def latest_records():
    with connect() as conn:
        rows = conn.execute("SELECT payload FROM analyses ORDER BY created_at DESC").fetchall()
    found = {}
    for row in rows:
        item = json.loads(row["payload"])
        if item["sample_id"] not in found:
            found[item["sample_id"]] = item
    return found


def evaluate(records):
    results = []
    for sample_id, expected in EXPECTED.items():
        item = records.get(sample_id)
        if item is None:
            results.append({"sample_id": sample_id, "pass": False, "reason": "missing_analysis"})
            continue
        if item.get("question") != get_spec(sample_id).default_question:
            results.append({"sample_id": sample_id, "analysis_id": item.get("analysis_id"),
                            "pass": False, "reason": "question_mismatch"})
            continue
        if item.get("run_status") != "completed" or not item.get("report"):
            results.append({"sample_id": sample_id, "analysis_id": item.get("analysis_id"),
                            "pass": False, "reason": "latest_analysis_failed",
                            "run_status": item.get("run_status"), "error_code": item.get("error_code"),
                            "error_detail": item.get("error_detail")})
            continue
        report = item["report"]
        view = sample_view(get_spec(sample_id))
        source = item.get("source") or {}
        provenance_valid = all(source.get(key) == view[key] for key in (
            "source_name", "source_url", "source_md5", "source_file_id", "values_sha256",
            "sample_rate_hz", "channel", "window_index", "rpm",
        ))
        saved_detection = item.get("detection") or {}
        expected_detection = view["detection"]
        detection_valid = all(
            math.isclose(saved_detection.get(key), expected_detection[key], rel_tol=1e-9, abs_tol=1e-12)
            if isinstance(expected_detection[key], float) and isinstance(saved_detection.get(key), (int, float))
            else saved_detection.get(key) == expected_detection[key]
            for key in expected_detection
        )
        evidence_ids = {x["chunk_id"] for x in item["evidence"]}
        evidence_integrity_valid = all(evidence_hash_valid(x) for x in item["evidence"])
        evidence_source_validity = all(evidence_source_valid(x) for x in item["evidence"])
        claims = report["possible_causes"] + report["recommended_checks"]
        citations_valid = all(x.get("evidence_ids") and set(x["evidence_ids"]) <= evidence_ids for x in claims)
        expected_status = report["status"] == expected
        empty_when_uncertain = expected != "insufficient_evidence" or not claims
        results.append({
            "sample_id": sample_id,
            "analysis_id": item["analysis_id"],
            "expected_status": expected,
            "actual_status": report["status"],
            "rms": saved_detection.get("rms"),
            "rms_ratio": saved_detection.get("rms_ratio"),
            "threshold_ratio": saved_detection.get("threshold_ratio"),
            "source": source,
            "latency_ms": item["latency_ms"],
            "token_usage": item["token_usage"],
            "citations_valid": bool(citations_valid),
            "evidence_integrity_valid": evidence_integrity_valid,
            "evidence_source_valid": evidence_source_validity,
            "provenance_valid": provenance_valid,
            "detection_valid": detection_valid,
            "pass": (expected_status and citations_valid and evidence_integrity_valid and evidence_source_validity
                     and provenance_valid and detection_valid and empty_when_uncertain),
            "claims_for_human_review": claims,
            "evidence_for_human_review": item["evidence"],
        })
    matches = search_vibration()
    retrieval_pass = bool(matches and matches[0]["page_number"] == 12)
    return {"retrieval_top_page": matches[0]["page_number"] if matches else None,
            "retrieval_pass": retrieval_pass, "cases": results,
            "automatic_pass": retrieval_pass and all(x["pass"] for x in results),
            "semantic_review": "pending_human_review"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="run fresh analyses; calls DeepSeek for case-b")
    args = parser.parse_args()
    if args.live:
        for sample_id in EXPECTED:
            run_analysis(sample_id, get_spec(sample_id).default_question)
    result = evaluate(latest_records())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("automatic_pass", result["automatic_pass"], "retrieval_top_page", result["retrieval_top_page"])
    for case in result["cases"]:
        print(case["sample_id"], case["pass"], case.get("actual_status", case.get("reason")))
    print("semantic citation review must be completed separately:", OUT)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

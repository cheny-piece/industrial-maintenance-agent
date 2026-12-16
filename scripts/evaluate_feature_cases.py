"""Evaluate label-blind feature reports; this is not a fault accuracy benchmark."""

import argparse
import json
from pathlib import Path

from app.feature_workflow import run_feature_analysis
from app.open_cases import case_catalog
from app.retrieval import evidence_hash_valid, evidence_source_valid
from app.storage import connect
from scripts.evaluate_open_data import metric_quality_flags


OUT = Path(__file__).resolve().parents[1] / "logs" / "feature_case_evaluation.json"


def latest_records() -> dict:
    with connect() as conn:
        rows = conn.execute("""SELECT analyses.payload, reviews.decision, reviews.note, reviews.reviewed_at
                               FROM analyses LEFT JOIN reviews USING (analysis_id)
                               ORDER BY analyses.created_at DESC""").fetchall()
    records = {}
    for row in rows:
        item = json.loads(row["payload"])
        item["review"] = ({"decision": row["decision"], "note": row["note"], "reviewed_at": row["reviewed_at"]}
                          if row["decision"] else None)
        if item.get("input_kind") == "feature_metrics" and item["sample_id"] not in records:
            records[item["sample_id"]] = item
    return records


def evaluate(records: dict) -> dict:
    cases = []
    for source in case_catalog():
        case_id = source["case_id"]
        item = records.get(case_id)
        if item is None:
            cases.append({"case_id": case_id, "pass": False, "reason": "missing_analysis"})
            continue
        if item.get("run_status") != "completed" or not item.get("report"):
            cases.append({"case_id": case_id, "analysis_id": item.get("analysis_id"),
                          "pass": False, "reason": "latest_analysis_failed",
                          "run_status": item.get("run_status"), "error_code": item.get("error_code"),
                          "error_detail": item.get("error_detail")})
            continue
        report = item["report"]
        flags = metric_quality_flags(source["metrics"])
        allowed = {e["chunk_id"] for e in item["evidence"]}
        evidence_integrity_valid = all(evidence_hash_valid(e) for e in item["evidence"])
        evidence_source_validity = all(evidence_source_valid(e) for e in item["evidence"])
        claims = report["possible_causes"] + report["recommended_checks"]
        cited = all(x.get("evidence_ids") and set(x["evidence_ids"]) <= allowed for x in claims)
        label_blind = "published_label" not in item and "published_state" not in item
        provenance_valid = (item.get("source") == source["source"] and item.get("source_row") == source["source_row"]
                            and item.get("source_md5") == source["source_md5"])
        quality_gate_pass = (not flags or (report["status"] == "insufficient_evidence" and not claims
                             and not item["evidence"] and item["model_id"] is None))
        passed = (report["status"] in ("exploratory", "insufficient_evidence") and cited
                  and evidence_integrity_valid and evidence_source_validity and label_blind and provenance_valid
                  and quality_gate_pass)
        cases.append({"case_id": case_id, "analysis_id": item["analysis_id"], "status": report["status"],
                      "citations_valid": bool(cited), "evidence_integrity_valid": evidence_integrity_valid,
                      "evidence_source_valid": evidence_source_validity,
                      "label_blind_record": label_blind, "provenance_valid": provenance_valid,
                      "data_quality_flags": flags, "quality_gate_pass": quality_gate_pass, "pass": passed,
                      "review_record": item["review"],
                      "claims_for_human_review": claims, "evidence_for_human_review": item["evidence"]})
    reviewed = sum(bool(c.get("review_record") and c["review_record"].get("note")) for c in cases)
    return {"source": "https://zenodo.org/records/16842422", "evaluation_scope": "report structure and citations only; no independent device split or fault accuracy", "cases": cases,
            "automatic_pass": all(c["pass"] for c in cases), "review_note_coverage": f"{reviewed}/{len(cases)}",
            "independent_engineer_review": "not_yet_conducted"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="analyze all seven cases using DeepSeek")
    args = parser.parse_args()
    if args.live:
        for case in case_catalog():
            run_feature_analysis(case["case_id"])
    result = evaluate(latest_records())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("automatic_pass", result["automatic_pass"], "completed", sum(c["pass"] for c in result["cases"]), "/", len(result["cases"]), "review_notes", result["review_note_coverage"])
    print(OUT)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

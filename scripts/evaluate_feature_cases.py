"""Evaluate label-blind feature reports; this is not a fault accuracy benchmark."""

import argparse
import json
from pathlib import Path

from app.feature_workflow import run_feature_analysis
from app.open_cases import case_catalog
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
        if item is None or item["run_status"] != "completed":
            cases.append({"case_id": case_id, "pass": False, "reason": "missing_completed_analysis"})
            continue
        report = item["report"]
        flags = metric_quality_flags(source["metrics"])
        allowed = {e["chunk_id"] for e in item["evidence"]}
        claims = report["possible_causes"] + report["recommended_checks"]
        cited = all(x.get("evidence_ids") and set(x["evidence_ids"]) <= allowed for x in claims)
        label_blind = "published_label" not in item and "published_state" not in item
        provenance_valid = (item.get("source") == source["source"] and item.get("source_row") == source["source_row"]
                            and item.get("source_md5") == source["source_md5"])
        quality_gate_pass = (not flags or (report["status"] == "insufficient_evidence" and not claims
                             and not item["evidence"] and item["model_id"] is None))
        passed = report["status"] in ("exploratory", "insufficient_evidence") and cited and label_blind and provenance_valid and quality_gate_pass
        cases.append({"case_id": case_id, "analysis_id": item["analysis_id"], "status": report["status"],
                      "citations_valid": bool(cited), "label_blind_record": label_blind, "provenance_valid": provenance_valid,
                      "data_quality_flags": flags, "quality_gate_pass": quality_gate_pass, "pass": passed,
                      "human_review": item["review"],
                      "claims_for_human_review": claims, "evidence_for_human_review": item["evidence"]})
    reviewed = sum(bool(c.get("human_review") and c["human_review"].get("note")) for c in cases)
    return {"source": "https://zenodo.org/records/16842422", "evaluation_scope": "report structure and citations only; no independent device split or fault accuracy", "cases": cases,
            "automatic_pass": all(c["pass"] for c in cases), "human_review_coverage": f"{reviewed}/{len(cases)}",
            "semantic_review": "recorded_for_all_cases" if reviewed == len(cases) else "pending_human_review"}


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
    print("automatic_pass", result["automatic_pass"], "completed", sum(c["pass"] for c in result["cases"]), "/", len(result["cases"]), "human_review", result["human_review_coverage"])
    print(OUT)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

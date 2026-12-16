"""Sanity check two held-out VIT recordings; not a generalization score."""

import argparse
import json
import math
from pathlib import Path

from app.data import get_spec, sample_view
from app.retrieval import evidence_hash_valid, evidence_source_valid
from app.storage import connect
from app.workflow import DIAGNOSTIC_LIMITATION, run_analysis


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "taper_case_evaluation.json"
REVIEW_PACKET = ROOT / "logs" / "taper_review_packet.md"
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
        evidence_source_validity = all(evidence_source_valid(entry) for entry in result.get("evidence", []))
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
        question_valid = result.get("question") == spec.default_question
        diagnostic_boundary_valid = expected == "normal" or DIAGNOSTIC_LIMITATION in report.get("limitations", [])
        passed = (result["run_status"] == "completed" and report.get("status") == expected
                  and question_valid and citations_valid and evidence_integrity_valid and evidence_source_validity
                  and provenance_valid and detection_valid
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
            "evidence_source_valid": evidence_source_validity,
            "provenance_valid": provenance_valid,
            "detection_valid": detection_valid,
            "question_valid": question_valid,
            "reason": "question_mismatch" if not question_valid else None,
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


def render_review_packet(result: dict) -> str:
    lines = [
        "# VIT 轴承维护报告独立复核单", "",
        "范围：1100 rpm、x 通道、两个留出录制文件的首个完整 1 秒窗口。",
        "自动通过仅表示结构、指标、来源与引用哈希一致；请逐条判断手册语义是否支持建议。",
        "请勿将开发者自查或本表空白项计作独立工程师审阅。", "",
    ]
    for case in result["cases"]:
        lines += [f"## {case['sample_id']}", ""]
        if not case.get("pass"):
            lines += [f"自动检查未通过：{case.get('reason') or case.get('error_code') or '查看 JSON 详情'}", ""]
            continue
        source = case["source"]
        lines += [
            f"- 分析 ID：`{case['analysis_id']}`",
            f"- 来源：{source['source_url']}",
            f"- 官方原文件 MD5：`{source['source_md5']}`；匿名文件 ID：`{source['source_file_id']}`",
            f"- 窗口 SHA-256：`{source['values_sha256']}`；窗口序号：{source['window_index']}",
            f"- RMS：{case['rms_g']:.6f} g；报告状态：`{case['actual_status']}`", "",
            "### 待核对的表述", "",
        ]
        claims = case["claims_for_human_review"]
        lines += [f"- {claim['text']} （引用：{', '.join(claim['evidence_ids'])}）" for claim in claims] or ["- 无", ""]
        lines += ["", "### 引用原文", ""]
        for evidence in case["evidence_for_human_review"]:
            lines += [f"#### {evidence['chunk_id']} · PDF 第 {evidence['page_number']} 页", "",
                      f"- 手册来源：{evidence['source_url']}",
                      f"- 手册 PDF SHA-256：`{evidence['source_pdf_sha256']}`", "",
                      evidence["text"], ""]
        if not case["evidence_for_human_review"]:
            lines += ["无引用片段。", ""]
        lines += ["### 工程师复核", "", "- [ ] 来源和工况适用范围已核对", "- [ ] 每条表述均由所引原文支持",
                  "- [ ] 没有把表格分类误写成确定因果或确诊", "- [ ] 建议检查动作适合现场约束",
                  "- 结论（确认/驳回）：", "- 具体理由：", "- 审阅者及日期：", ""]
    return "\n".join(lines)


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
    REVIEW_PACKET.write_text(render_review_packet(result), encoding="utf-8")
    for case in result["cases"]:
        print(case["sample_id"], case["pass"], case["actual_status"])
    print("automatic_pass", result["automatic_pass"], "review_notes", result["review_note_coverage"], OUT, REVIEW_PACKET)
    if not result["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

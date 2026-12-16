from hashlib import sha256

from app import retrieval
from scripts import evaluate_feature_cases


def test_review_note_coverage_does_not_imply_independent_review(monkeypatch, tmp_path):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"source")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    source = {"case_id": "one", "source": "source", "source_row": 2, "source_md5": "hash",
              "metrics": {"a-RMS": 1.0, "a-Peak": 2.0, "Crest": 2.0}}
    monkeypatch.setattr(evaluate_feature_cases, "case_catalog", lambda: [source])
    record = {"analysis_id": "a", "run_status": "completed", "source": "source", "source_row": 2,
              "source_md5": "hash", "evidence": [{"chunk_id": "p12", "text": "manual",
                                                   "text_hash": sha256(b"manual").hexdigest(),
                                                   "source_url": retrieval.PDF_SOURCE_URL,
                                                   "source_pdf_sha256": sha256(b"source").hexdigest()}], "model_id": "test",
              "report": {"status": "exploratory", "possible_causes": [], "recommended_checks": []},
              "review": {"decision": "confirmed", "note": "引用支持待检查方向。"}}
    result = evaluate_feature_cases.evaluate({"one": record})
    assert result["automatic_pass"]
    assert result["review_note_coverage"] == "1/1"
    assert result["independent_engineer_review"] == "not_yet_conducted"
    record["evidence"][0]["source_pdf_sha256"] = "wrong"
    assert not evaluate_feature_cases.evaluate({"one": record})["cases"][0]["evidence_source_valid"]
    record["evidence"][0]["source_pdf_sha256"] = sha256(b"source").hexdigest()
    record["evidence"][0]["text"] = "changed"
    corrupted = evaluate_feature_cases.evaluate({"one": record})
    assert not corrupted["cases"][0]["evidence_integrity_valid"]
    assert not corrupted["automatic_pass"]


def test_feature_latest_failure_exposes_safe_error_detail(monkeypatch):
    monkeypatch.setattr(evaluate_feature_cases, "case_catalog", lambda: [{"case_id": "one"}])
    record = {"analysis_id": "latest", "run_status": "failed", "report": None,
              "error_code": "llm_failed", "error_detail": "timeout"}
    result = evaluate_feature_cases.evaluate({"one": record})
    case = result["cases"][0]
    assert not result["automatic_pass"]
    assert case["reason"] == "latest_analysis_failed"
    assert case["error_detail"] == "timeout"

from hashlib import sha256

from app import retrieval, storage
from app.workflow import DIAGNOSTIC_LIMITATION
from scripts import evaluate_taper_cases as evaluation


def evidence(chunk_id):
    return {"chunk_id": chunk_id, "text": "manual", "text_hash": sha256(b"manual").hexdigest()}


def test_evaluation_rejects_missing_provenance_and_unsupported_anomaly(monkeypatch):
    source = {
        "source_name": "VIT taper bearing", "source_url": "https://zenodo.org/records/22109737",
        "source_md5": "official-md5", "source_file_id": "anonymous",
        "values_sha256": "window-hash", "sample_rate_hz": 12800,
        "channel": "x", "window_index": 0, "rpm": 1100,
    }
    expected_detection = {"rms": 0.3, "threshold_ratio": 1.1, "is_anomaly": False}
    monkeypatch.setattr(evaluation, "sample_view", lambda spec: {**source, "detection": expected_detection})

    def record(sample_id, status):
        return {
            "analysis_id": sample_id, "run_status": "completed",
            "question": evaluation.get_spec(sample_id).default_question,
            "source": source.copy(), "detection": expected_detection.copy(), "evidence": [],
            "report": {"status": status, "possible_causes": [], "recommended_checks": []},
        }

    healthy = record("case-d", "normal")
    fault = record("case-e", "anomaly")
    result = evaluation.evaluate({"case-d": healthy, "case-e": fault})
    assert result["cases"][0]["pass"]
    assert not result["cases"][1]["pass"]
    assert not result["cases"][1]["citations_valid"]
    assert result["review_note_coverage"] == "0/2"

    fault["report"]["recommended_checks"] = [{"text": "inspect", "evidence_ids": ["chunk-1"]}]
    fault["evidence"] = [evidence("chunk-1")]
    fault["source"]["rpm"] = 1300
    result = evaluation.evaluate({"case-d": healthy, "case-e": fault})
    assert result["cases"][1]["citations_valid"]
    assert not result["cases"][1]["provenance_valid"]
    assert not result["automatic_pass"]
    fault["review"] = {"decision": "rejected", "note": "  ", "reviewed_at": "now"}
    healthy["review"] = {"decision": "confirmed", "note": "引用已核对", "reviewed_at": "now"}
    result = evaluation.evaluate({"case-d": healthy, "case-e": fault})
    assert result["review_note_coverage"] == "1/2"
    assert result["semantic_review"] == "pending_independent_engineer_review"
    fault["source"] = source.copy()
    fault["source"]["source_md5"] = "wrong-md5"
    assert not evaluation.evaluate({"case-d": healthy, "case-e": fault})["cases"][1]["provenance_valid"]


def test_evaluation_rejects_stale_detection_even_with_matching_window(monkeypatch):
    source = {
        "source_name": "VIT taper bearing", "source_url": "https://zenodo.org/records/22109737",
        "source_md5": "official-md5", "source_file_id": "anonymous",
        "values_sha256": "window-hash", "sample_rate_hz": 12800,
        "channel": "x", "window_index": 0, "rpm": 1100,
    }
    detection = {"rms": 0.2, "baseline_rms": 0.2, "rms_ratio": 1.0,
                 "threshold_ratio": 1.1, "is_anomaly": False}
    monkeypatch.setattr(evaluation, "sample_view", lambda spec: {**source, "detection": detection})
    record = {"analysis_id": "test", "run_status": "completed", "source": source,
              "question": evaluation.get_spec("case-d").default_question,
              "detection": {**detection, "rms": 0.3}, "evidence": [],
              "report": {"status": "normal", "possible_causes": [], "recommended_checks": []}}
    result = evaluation.evaluate({"case-d": record})
    assert result["cases"][0]["provenance_valid"]
    assert not result["cases"][0]["detection_valid"]
    assert not result["cases"][0]["pass"]


def test_latest_failed_run_cannot_be_hidden_by_older_success(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    monkeypatch.setattr(evaluation, "connect", storage.connect)
    for analysis_id, status, timestamp in (
        ("old", "completed", "2026-01-01T00:00:00+00:00"),
        ("new", "failed", "2026-01-02T00:00:00+00:00"),
    ):
        storage.save_analysis({
            "analysis_id": analysis_id, "sample_id": "case-e", "created_at": timestamp,
            "run_status": status, "error_code": "llm_failed" if status == "failed" else None,
        })
    latest = evaluation.latest_records()
    assert latest["case-e"]["analysis_id"] == "new"
    monkeypatch.setattr(evaluation, "sample_view", lambda spec: {
        "source_name": "VIT taper bearing", "source_url": "https://zenodo.org/records/22109737",
        "source_md5": "official-md5", "source_file_id": "anonymous",
        "values_sha256": "hash", "sample_rate_hz": 12800, "channel": "x",
        "window_index": 0, "rpm": 1100, "detection": {"rms": 0.2},
    })
    result = evaluation.evaluate(latest)
    assert not result["automatic_pass"]
    assert result["cases"][1]["error_code"] == "llm_failed"


def test_anomaly_evaluation_requires_diagnostic_boundary(monkeypatch, tmp_path):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"source")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    source = {"source_name": "VIT taper bearing", "source_url": "https://zenodo.org/records/22109737",
              "source_md5": "official-md5", "source_file_id": "anonymous",
              "values_sha256": "hash", "sample_rate_hz": 12800,
              "channel": "x", "window_index": 0, "rpm": 1100}
    detection = {"rms": 0.6, "is_anomaly": True}
    monkeypatch.setattr(evaluation, "sample_view", lambda spec: {**source, "detection": detection})
    record = {"analysis_id": "test", "run_status": "completed", "source": source,
              "question": evaluation.get_spec("case-e").default_question,
              "detection": detection, "evidence": [evidence("p12")],
              "report": {"status": "anomaly", "possible_causes": [],
                         "recommended_checks": [{"text": "inspect", "evidence_ids": ["p12"]}],
                         "limitations": []}}
    record["evidence"][0].update({"source_url": retrieval.PDF_SOURCE_URL,
                                   "source_pdf_sha256": sha256(b"source").hexdigest()})
    first = evaluation.evaluate({"case-e": record})["cases"][1]
    assert first["citations_valid"] and first["provenance_valid"] and first["detection_valid"]
    assert not first["diagnostic_boundary_valid"] and not first["pass"]
    record["report"]["limitations"].append(DIAGNOSTIC_LIMITATION)
    second = evaluation.evaluate({"case-e": record})["cases"][1]
    assert second["diagnostic_boundary_valid"] and second["pass"]
    record["evidence"][0]["text"] = "changed"
    third = evaluation.evaluate({"case-e": record})["cases"][1]
    assert not third["evidence_integrity_valid"] and not third["pass"]
    record["evidence"][0]["text"] = "manual"
    record["question"] = "另一种问题"
    fourth = evaluation.evaluate({"case-e": record})["cases"][1]
    assert not fourth["question_valid"] and not fourth["pass"]

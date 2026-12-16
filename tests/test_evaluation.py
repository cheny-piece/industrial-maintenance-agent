from hashlib import sha256

from app import retrieval, storage
from app.data import get_spec
from scripts import evaluate


def test_cwru_latest_failure_is_reported_instead_of_older_success(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    monkeypatch.setattr(evaluate, "connect", storage.connect)
    monkeypatch.setattr(evaluate, "search_vibration", lambda: [{"page_number": 12}])
    for analysis_id, run_status, created_at in (
        ("old", "completed", "2026-01-01T00:00:00+00:00"),
        ("new", "failed", "2026-01-02T00:00:00+00:00"),
    ):
        storage.save_analysis({
            "analysis_id": analysis_id, "sample_id": "case-b", "created_at": created_at,
            "question": get_spec("case-b").default_question,
            "run_status": run_status, "error_code": "llm_failed" if run_status == "failed" else None,
            "error_detail": "http_503" if run_status == "failed" else None,
            "report": None if run_status == "failed" else {"status": "anomaly"},
        })
    latest = evaluate.latest_records()
    assert latest["case-b"]["analysis_id"] == "new"
    case = evaluate.evaluate(latest)["cases"][1]
    assert not case["pass"]
    assert case["reason"] == "latest_analysis_failed"
    assert case["error_code"] == "llm_failed"
    assert case["error_detail"] == "http_503"


def test_cwru_custom_question_cannot_pass_fixed_case(monkeypatch):
    monkeypatch.setattr(evaluate, "search_vibration", lambda: [{"page_number": 12}])
    record = {"analysis_id": "custom", "sample_id": "case-a", "run_status": "completed",
              "question": "另一种问题", "report": {"status": "normal"}}
    result = evaluate.evaluate({"case-a": record})
    assert not result["cases"][0]["pass"]
    assert result["cases"][0]["reason"] == "question_mismatch"


def test_cwru_evaluation_recomputes_source_and_rms(monkeypatch):
    monkeypatch.setattr(evaluate, "search_vibration", lambda: [{"page_number": 12}])
    source = {"source_name": "CWRU bearing", "source_url": "official",
              "source_md5": None, "source_file_id": "97", "values_sha256": "window",
              "sample_rate_hz": 12000, "channel": "DE", "window_index": 10, "rpm": None}
    detection = {"rms": 0.1, "baseline_rms": 0.1, "rms_ratio": 1.0,
                 "threshold_ratio": 1.1, "is_anomaly": False}
    monkeypatch.setattr(evaluate, "sample_view", lambda spec: {**source, "detection": detection})
    record = {"analysis_id": "a", "run_status": "completed",
              "question": get_spec("case-a").default_question,
              "source": source.copy(), "detection": detection.copy(), "evidence": [],
              "report": {"status": "normal", "possible_causes": [], "recommended_checks": []},
              "latency_ms": 1, "token_usage": {}}
    assert evaluate.evaluate({"case-a": record})["cases"][0]["pass"]
    record["source"]["values_sha256"] = "other-window"
    changed_source = evaluate.evaluate({"case-a": record})["cases"][0]
    assert not changed_source["provenance_valid"] and not changed_source["pass"]
    record["source"] = source.copy()
    record["detection"]["rms"] = 0.2
    changed_rms = evaluate.evaluate({"case-a": record})["cases"][0]
    assert not changed_rms["detection_valid"] and not changed_rms["pass"]


def test_cwru_evaluation_rejects_unverified_pdf_source(monkeypatch, tmp_path):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"source")
    monkeypatch.setattr(retrieval, "PDF_PATH", pdf)
    monkeypatch.setattr(evaluate, "search_vibration", lambda: [{"page_number": 12}])
    source = {"source_name": "CWRU bearing", "source_url": "official",
              "source_md5": None, "source_file_id": "105", "values_sha256": "window",
              "sample_rate_hz": 12000, "channel": "DE", "window_index": 0, "rpm": None}
    detection = {"rms": 0.3, "baseline_rms": 0.1, "rms_ratio": 3.0,
                 "threshold_ratio": 1.1, "is_anomaly": True}
    monkeypatch.setattr(evaluate, "sample_view", lambda spec: {**source, "detection": detection})
    record = {
        "analysis_id": "b", "run_status": "completed",
        "question": get_spec("case-b").default_question,
        "source": source.copy(), "detection": detection.copy(),
        "evidence": [{
            "chunk_id": "skf-p012-c01", "text": "manual",
            "text_hash": sha256(b"manual").hexdigest(),
            "source_url": retrieval.PDF_SOURCE_URL,
            "source_pdf_sha256": sha256(b"source").hexdigest(),
        }],
        "report": {"status": "anomaly", "possible_causes": [],
                   "recommended_checks": [{"text": "check", "evidence_ids": ["skf-p012-c01"]}]},
        "latency_ms": 1, "token_usage": {},
    }
    assert evaluate.evaluate({"case-b": record})["cases"][1]["pass"]
    record["evidence"][0]["source_pdf_sha256"] = "wrong"
    tampered = evaluate.evaluate({"case-b": record})["cases"][1]
    assert not tampered["evidence_source_valid"] and not tampered["pass"]

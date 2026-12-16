import numpy as np
from fastapi.testclient import TestClient
from scipy.io import savemat

from app import data, storage, workflow
from app.main import app


def test_analysis_and_review_persist_without_exposing_fault_label(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    data.load_signal.cache_clear()
    data.baseline.cache_clear()
    savemat(tmp_path / "97.mat", {"X097_DE_time": np.ones(data.WINDOW_SIZE * 11) * 0.1})
    savemat(tmp_path / "105.mat", {"X105_DE_time": np.ones(data.WINDOW_SIZE * 2) * 0.4})
    evidence = [{"chunk_id": "p12-c1", "page_number": 12, "text": "Excessive vibration: inspect bearing fit."}]
    monkeypatch.setattr(workflow, "search_vibration", lambda: evidence)
    monkeypatch.setattr(workflow, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)
    monkeypatch.setattr(workflow, "_request_report", lambda state: (
        {"status": "anomaly", "observations": ["RMS 升高"], "possible_causes": [],
         "recommended_checks": [{"text": "检查配合", "evidence_ids": ["p12-c1"]}], "limitations": []},
        {"input_tokens": 10, "output_tokens": 10}, "test-model",
    ))
    try:
        client = TestClient(app)
        result = client.post("/api/analyses", json={"sample_id": "case-b"})
        assert result.status_code == 201
        body = result.json()
        assert body["report"]["status"] == "anomaly"
        assert "condition_label" not in str(body)
        analysis_id = body["analysis_id"]
        missing_note = client.post(f"/api/analyses/{analysis_id}/review", json={"decision": "confirmed", "note": "  "})
        assert missing_note.status_code == 400
        assert missing_note.json()["detail"]["code"] == "invalid_review_note"
        assert client.post(f"/api/analyses/{analysis_id}/review", json={"decision": "confirmed", "note": "已核对振动表引用，仅认可排查方向"}).status_code == 201
        assert client.get(f"/api/analyses/{analysis_id}").json()["review"]["decision"] == "confirmed"
        assert client.get(f"/api/analyses/{analysis_id}").json()["review"]["note"] == "已核对振动表引用，仅认可排查方向"
        assert client.post(f"/api/analyses/{analysis_id}/review", json={"decision": "rejected", "note": "重复复核"}).status_code == 409
    finally:
        data.load_signal.cache_clear()
        data.baseline.cache_clear()


def test_verify_rejects_fabricated_citation():
    state = {"evidence": [{"chunk_id": "real"}], "report": {
        "status": "anomaly", "observations": [], "possible_causes": [],
        "recommended_checks": [{"text": "检查", "evidence_ids": ["invented"]}], "limitations": [],
    }}
    result = workflow.verify(state)
    assert result["report"]["status"] == "insufficient_evidence"
    assert result["report"]["recommended_checks"] == []


def test_custom_question_stops_before_retrieval_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    data.load_signal.cache_clear()
    data.baseline.cache_clear()
    savemat(tmp_path / "97.mat", {"X097_DE_time": np.ones(data.WINDOW_SIZE * 11) * 0.1})
    savemat(tmp_path / "105.mat", {"X105_DE_time": np.ones(data.WINDOW_SIZE * 2) * 0.4})
    def unexpected():
        raise AssertionError("custom question must not retrieve")
    monkeypatch.setattr(workflow, "search_vibration", unexpected)
    monkeypatch.setattr(workflow, "_request_report", lambda state: (_ for _ in ()).throw(AssertionError("must not call model")))
    try:
        result = workflow.run_analysis("case-b", "轴承寿命还有多久？")
        assert result["run_status"] == "completed"
        assert result["report"]["status"] == "insufficient_evidence"
        assert "自定义问题" in result["report"]["limitations"][0]
        assert result["evidence"] == []
        assert result["model_id"] is None
    finally:
        data.load_signal.cache_clear()
        data.baseline.cache_clear()


def test_verify_rejects_anomaly_when_measured_rms_is_normal():
    state = {"detection": {"is_anomaly": False, "rms": 0.2},
             "evidence": [{"chunk_id": "p12-c1"}],
             "report": {"status": "anomaly", "observations": [], "possible_causes": [],
                        "recommended_checks": [{"text": "检查", "evidence_ids": ["p12-c1"]}],
                        "limitations": []}}
    report = workflow.verify(state)["report"]
    assert report["status"] == "insufficient_evidence"
    assert report["recommended_checks"] == []


def test_verify_adds_fixed_diagnostic_boundary_to_valid_anomaly():
    state = {"detection": {"is_anomaly": True, "rms": 0.4},
             "evidence": [{"chunk_id": "p12-c1"}],
             "report": {"status": "anomaly", "observations": [], "possible_causes": [],
                        "recommended_checks": [{"text": "检查", "evidence_ids": ["p12-c1"]}],
                        "limitations": []}}
    report = workflow.verify(state)["report"]
    assert report["status"] == "anomaly"
    assert workflow.DIAGNOSTIC_LIMITATION in report["limitations"]


def test_verify_rejects_observed_unsupported_causal_direction():
    state = {"detection": {"is_anomaly": True, "rms": 0.4},
             "evidence": [{"chunk_id": "p12-c1"}],
             "report": {"status": "anomaly", "observations": [],
                        "possible_causes": [{"text": "金属间接触导致滚动体滑动", "evidence_ids": ["p12-c1"]}],
                        "recommended_checks": [], "limitations": []}}
    report = workflow.verify(state)["report"]
    assert report["status"] == "insufficient_evidence"
    assert report["possible_causes"] == []


def test_controlled_chinese_question_retrieves_or_rejects_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    data.load_signal.cache_clear()
    data.baseline.cache_clear()
    savemat(tmp_path / "97.mat", {"X097_DE_time": np.ones(data.WINDOW_SIZE * 11) * 0.1})
    savemat(tmp_path / "105.mat", {"X105_DE_time": np.ones(data.WINDOW_SIZE * 2) * 0.4})
    monkeypatch.setattr(workflow, "search_for_question", lambda q: [] if "天气" in q else [
        {"chunk_id": "p12-c1", "page_number": 12, "text": "Excessive vibration: inspect bearing fit."}
    ])
    monkeypatch.setattr(workflow, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)
    monkeypatch.setattr(workflow, "_request_report", lambda state: (
        {"status": "anomaly", "observations": ["振动升高"], "possible_causes": [],
         "recommended_checks": [{"text": "检查轴承配合", "evidence_ids": ["p12-c1"]}], "limitations": []},
        {"input_tokens": 10, "output_tokens": 10}, "test-model",
    ))
    try:
        rejected = workflow.run_analysis("case-b", "今天北京天气怎么样？")
        assert rejected["report"]["status"] == "insufficient_evidence"
        assert rejected["evidence"] == []
        assert rejected["model_id"] is None

        accepted = workflow.run_analysis("case-b", "振动偏高和配合松动怎么排查？")
        assert accepted["report"]["status"] == "anomaly"
        assert accepted["evidence"][0]["chunk_id"] == "p12-c1"
    finally:
        data.load_signal.cache_clear()
        data.baseline.cache_clear()

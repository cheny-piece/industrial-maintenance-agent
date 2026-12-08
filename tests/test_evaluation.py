from app import storage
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

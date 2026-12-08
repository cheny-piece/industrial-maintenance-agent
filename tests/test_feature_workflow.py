from app import feature_workflow

from fastapi.testclient import TestClient

from app import main, storage


def test_feature_input_excludes_published_label(monkeypatch):
    monkeypatch.setattr(feature_workflow, "get_case", lambda case_id: {
        "case_id": case_id, "published_label": 4, "published_state": "inner_race_fault",
        "metrics": {"a-RMS": 5.0, "Temperature": 7.5},
    })
    result = feature_workflow.load_metrics({"case_id": "example"})
    assert result == {"metrics": {"a-RMS": 5.0, "Temperature": 7.5}}


def test_feature_report_rejects_unknown_citation():
    result = feature_workflow.verify({
        "evidence": [{"chunk_id": "real"}],
        "report": {"status": "exploratory", "observations": [], "limitations": [],
                   "possible_causes": [{"text": "检查", "evidence_ids": ["invented"]}],
                   "recommended_checks": []},
    })
    assert result["report"]["status"] == "insufficient_evidence"
    assert result["report"]["possible_causes"] == []


def test_inconsistent_metrics_skip_model_and_attribution():
    state = {"metrics": {"a-RMS": 3.0, "a-Peak": 0.5, "Crest": 23.0}}
    assert feature_workflow.route_after_metrics(state) == "quality_hold"
    result = feature_workflow.quality_hold(state)
    assert result["report"]["status"] == "insufficient_evidence"
    assert result["report"]["possible_causes"] == []
    assert result["report"]["recommended_checks"] == []
    assert result["token_usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_public_label_is_absent_from_catalog_until_case_review(tmp_path, monkeypatch):
    case = {"case_id": "zenodo-case-opaque", "published_label": 4,
            "published_state": "inner_race_fault", "label_group_rows": 100,
            "metrics": {"a-RMS": 1.0}, "source_row": 12}
    monkeypatch.setattr(main, "case_catalog", lambda: [case])
    monkeypatch.setattr(main, "get_case", lambda case_id: case if case_id == case["case_id"] else None)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    client = TestClient(main.app)
    catalog = client.get("/api/open-cases")
    assert catalog.status_code == 200
    assert "published_label" not in str(catalog.json())
    assert "published_state" not in str(catalog.json())
    assert "label_group_rows" not in str(catalog.json())
    storage.save_analysis({"analysis_id": "analysis-1", "sample_id": case["case_id"],
                           "created_at": "2026-01-01T00:00:00Z", "input_kind": "feature_metrics",
                           "run_status": "completed"})
    url = f"/api/open-cases/{case['case_id']}/label?analysis_id=analysis-1"
    assert client.get(url).status_code == 403
    storage.save_review("analysis-1", "rejected", "引用不支持建议", "2026-01-01T00:01:00Z")
    assert client.get(url).json() == {"published_label": 4, "published_state": "inner_race_fault"}

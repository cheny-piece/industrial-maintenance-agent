from app import feature_workflow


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

from scripts import evaluate_feature_cases


def test_review_note_coverage_does_not_imply_independent_review(monkeypatch):
    source = {"case_id": "one", "source": "source", "source_row": 2, "source_md5": "hash",
              "metrics": {"a-RMS": 1.0, "a-Peak": 2.0, "Crest": 2.0}}
    monkeypatch.setattr(evaluate_feature_cases, "case_catalog", lambda: [source])
    record = {"analysis_id": "a", "run_status": "completed", "source": "source", "source_row": 2,
              "source_md5": "hash", "evidence": [{"chunk_id": "p12"}], "model_id": "test",
              "report": {"status": "exploratory", "possible_causes": [], "recommended_checks": []},
              "review": {"decision": "confirmed", "note": "引用支持待检查方向。"}}
    result = evaluate_feature_cases.evaluate({"one": record})
    assert result["automatic_pass"]
    assert result["review_note_coverage"] == "1/1"
    assert result["independent_engineer_review"] == "not_yet_conducted"

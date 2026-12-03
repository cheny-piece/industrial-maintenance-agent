from scripts import evaluate_taper_cases as evaluation


def test_evaluation_rejects_missing_provenance_and_unsupported_anomaly(monkeypatch):
    source = {
        "source_name": "VIT taper bearing", "source_file_id": "anonymous",
        "values_sha256": "window-hash", "sample_rate_hz": 12800,
        "channel": "x", "window_index": 0, "rpm": 1100,
    }
    monkeypatch.setattr(evaluation, "sample_view", lambda spec: source)

    def record(sample_id, status):
        return {
            "analysis_id": sample_id, "run_status": "completed",
            "source": source.copy(), "detection": {"rms": 0.3}, "evidence": [],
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
    fault["evidence"] = [{"chunk_id": "chunk-1"}]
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

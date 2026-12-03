from scripts import audit_taper_speed as audit


def test_cross_speed_audit_exposes_healthy_false_alarms(monkeypatch):
    monkeypatch.setattr(audit, "validate_one", lambda label, filename, md5: {"label": label, "md5": md5, "rows": 12800})
    monkeypatch.setattr(audit, "taper_baseline", lambda: (0.2, 0.25))
    levels = {
        "H_Trail_1_at_1100_rpm.xlsx": [0.2, 0.22],
        "H_Trail_2_at_1100_rpm.xlsx": [0.21],
        "F1_trail1_1100_rpm.xlsx": [0.5],
        "F1_trail2_1100_rpm.xlsx": [0.55],
        "H_Trail_1_at_1300_rpm.xlsx": [0.2, 0.24],
        "H_Trail_2_at_1300_rpm.xlsx": [0.3, 0.31],
        "F1_trail1_1300_rpm.xlsx": [0.6],
        "F1_trail2_1300_rpm.xlsx": [0.55],
    }
    monkeypatch.setattr(audit, "window_rms", lambda filename: levels[filename])
    result = audit.audit()
    assert result["healthy_1300_holdout_false_alarms_with_1100_threshold"] == 2
    assert result["healthy_1300_holdout_windows"] == 2
    assert [x["above_1100_threshold"] for x in result["recordings_1100"]] == [0, 0, 1, 1]
    assert result["healthy_1300_holdout_false_alarms_with_1300_threshold"] == 2
    assert not result["cross_speed_transfer_supported"]
    healthy = next(x for x in result["recordings_1300"] if x["recording"] == "healthy_1300_trial_2")
    assert healthy["above_1300_threshold"] == 2

    levels["H_Trail_2_at_1300_rpm.xlsx"] = [0.2, 0.21]
    levels["F1_trail2_1300_rpm.xlsx"] = [0.2]
    result = audit.audit()
    assert result["healthy_1300_holdout_false_alarms_with_1100_threshold"] == 0
    assert not result["cross_speed_transfer_supported"]

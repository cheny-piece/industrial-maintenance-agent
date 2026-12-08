import pytest
from hashlib import md5

from scripts import audit_taper_speed as audit
from app import source_manifest


def test_duplicate_trial_checks_bytes_and_missing_counterpart(tmp_path, monkeypatch):
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    first = folder / "H_Trail_2_at_1300_rpm.xlsx"
    counterpart = folder / audit.DUPLICATE_1500
    first.write_bytes(b"same recording")
    monkeypatch.setattr(audit, "RAW_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        audit.verify_duplicate_trial()
    counterpart.write_bytes(first.read_bytes())
    monkeypatch.setitem(source_manifest.TAPER_MD5, counterpart.name, md5(counterpart.read_bytes()).hexdigest())
    assert audit.verify_duplicate_trial()
    first.write_bytes(b"different recording")
    assert not audit.verify_duplicate_trial()


def test_cross_speed_audit_exposes_healthy_false_alarms(monkeypatch):
    monkeypatch.setattr(audit, "validate_one", lambda label, filename, md5: {"label": label, "md5": md5, "rows": 12800})
    monkeypatch.setattr(audit, "verify_duplicate_trial", lambda: True)
    monkeypatch.setattr(audit, "taper_baseline", lambda: (0.2, 0.25))
    levels = {
        "H_Trail_1_at_1100_rpm.xlsx": [0.2, 0.22],
        "H_Trail_2_at_1100_rpm.xlsx": [0.21],
        "F1_trail1_1100_rpm.xlsx": [0.5],
        "F1_trail2_1100_rpm.xlsx": [0.55],
        "H_Trail_1_at_1300_rpm.xlsx": [0.3, 0.24],
        "H_Trail_2_at_1300_rpm.xlsx": [0.3, 0.31],
        "F1_trail1_1300_rpm.xlsx": [0.6],
        "F1_trail2_1300_rpm.xlsx": [0.55],
    }
    monkeypatch.setattr(audit, "window_rms", lambda filename: levels[filename])
    result = audit.audit()
    assert result["healthy_1300_holdout_false_alarms_with_1100_threshold"] == 1
    assert result["healthy_1300_holdout_windows"] == 2
    assert [x["above_1100_threshold"] for x in result["recordings_1100"]] == [0, 0, 1, 1]
    assert result["held_out_1100_recordings"] == {"count": 3, "matches_expected_condition": 3}
    assert result["1300_recordings_with_1100_threshold"] == {"count": 3, "matches_expected_condition": 2}
    assert result["recordings_1100"][0]["role"] == "threshold_training"
    assert result["recordings_1300"][0]["recording_alert"]
    assert not result["recordings_1300"][0]["recording_match"]
    assert result["excluded_recording"]["byte_identical"]
    assert all(x["recording"] != "healthy_1300_trial_2" for x in result["recordings_1300"])
    assert result["cross_speed_transfer_assessment"] == "observed_failure"

    levels["H_Trail_1_at_1300_rpm.xlsx"] = [0.2, 0.21]
    levels["F1_trail2_1300_rpm.xlsx"] = [0.2]
    result = audit.audit()
    assert result["healthy_1300_holdout_false_alarms_with_1100_threshold"] == 0
    assert result["cross_speed_transfer_assessment"] == "observed_failure"
    assert result["1300_recordings_with_1100_threshold"] == {"count": 3, "matches_expected_condition": 2}

    levels["F1_trail2_1300_rpm.xlsx"] = [0.55]
    result = audit.audit()
    assert result["cross_speed_transfer_assessment"] == "inconclusive"
    assert result["1300_recordings_with_1100_threshold"] == {"count": 3, "matches_expected_condition": 3}

    monkeypatch.setattr(audit, "verify_duplicate_trial", lambda: False)
    with pytest.raises(ValueError, match="重复性"):
        audit.audit()

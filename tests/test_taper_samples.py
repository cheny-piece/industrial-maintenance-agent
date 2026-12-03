import numpy as np

from app import data


def test_taper_held_out_sample_uses_own_baseline_and_centered_rms(monkeypatch):
    rate = data.TAPER_RATE_HZ
    t = np.arange(rate) / rate
    healthy = np.sin(2 * np.pi * 50 * t)
    fault = 3 * healthy
    signals = {
        "H_Trail_1_at_1100_rpm.xlsx": np.tile(healthy, 3) + 4,
        "H_Trail_2_at_1100_rpm.xlsx": healthy + 4,
        "F1_trail2_1100_rpm.xlsx": fault + 4,
    }
    monkeypatch.setattr(data, "load_taper_signal", lambda name: signals[name])
    data.taper_baseline.cache_clear()
    try:
        normal = data.detection(data.get_spec("case-d"))
        anomaly = data.detection(data.get_spec("case-e"))
        assert normal["method_version"] == "vit-1100rpm-x-centered-rms-v1"
        assert normal["unit"] == "g"
        assert not normal["is_anomaly"]
        assert anomaly["is_anomaly"]
        assert anomaly["rms_ratio"] > 2.5
        assert data.sample_view(data.get_spec("case-e"))["source_file_id"] != "F1_trail2_1100_rpm.xlsx"
    finally:
        data.taper_baseline.cache_clear()

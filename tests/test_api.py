import numpy as np
from fastapi.testclient import TestClient
from scipy.io import savemat

from app import data
from app.main import app


def test_sample_api_reads_full_window_but_returns_bounded_plot(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    data.load_signal.cache_clear()
    data.baseline.cache_clear()
    try:
        normal = np.ones(data.WINDOW_SIZE * 11) * 0.1
        fault = np.ones(data.WINDOW_SIZE * 2) * 0.4
        savemat(tmp_path / "97.mat", {"X097_DE_time": normal})
        savemat(tmp_path / "105.mat", {"X105_DE_time": fault})

        client = TestClient(app)
        listed = client.get("/api/samples")
        assert listed.status_code == 200
        assert len(listed.json()) == 3
        assert set(listed.json()[0]) == {"sample_id", "default_question"}
        assert "condition_label" not in str(listed.json())

        detail = client.get("/api/samples/case-b")
        assert detail.status_code == 200
        assert len(detail.json()["plot_points"]) == data.MAX_PLOT_POINTS
        assert detail.json()["detection"]["is_anomaly"] is True
        assert len(detail.json()["values_sha256"]) == 64
        assert client.get("/api/samples/unknown").status_code == 404
    finally:
        data.load_signal.cache_clear()
        data.baseline.cache_clear()


def test_missing_data_is_reported_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    data.load_signal.cache_clear()
    data.baseline.cache_clear()
    try:
        response = TestClient(app).get("/api/samples/case-a")
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "data_unavailable"
    finally:
        data.load_signal.cache_clear()
        data.baseline.cache_clear()


def test_list_samples_works_with_only_vit_data(tmp_path, monkeypatch):
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    for filename in ("H_Trail_1_at_1100_rpm.xlsx", "H_Trail_2_at_1100_rpm.xlsx", "F1_trail2_1100_rpm.xlsx"):
        (folder / filename).touch()
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    signal = np.tile(np.sin(2 * np.pi * 50 * np.arange(data.TAPER_WINDOW_SIZE) / data.TAPER_RATE_HZ), 2)
    monkeypatch.setattr(data, "load_taper_signal", lambda filename: signal)
    monkeypatch.setattr(data, "load_taper_window", lambda filename, index: signal[index * data.TAPER_WINDOW_SIZE:(index + 1) * data.TAPER_WINDOW_SIZE])
    response = TestClient(app).get("/api/samples")
    assert response.status_code == 200
    assert [item["sample_id"] for item in response.json()] == ["case-d", "case-e"]


def test_zero_baseline_is_reported_as_unavailable(tmp_path, monkeypatch):
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    for filename in ("H_Trail_1_at_1100_rpm.xlsx", "H_Trail_2_at_1100_rpm.xlsx"):
        (folder / filename).touch()
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(data, "load_taper_signal", lambda filename: np.ones(data.TAPER_WINDOW_SIZE * 2))
    monkeypatch.setattr(data, "load_taper_window", lambda filename, index: np.ones(data.TAPER_WINDOW_SIZE))
    response = TestClient(app).get("/api/samples/case-d")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "data_unavailable"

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

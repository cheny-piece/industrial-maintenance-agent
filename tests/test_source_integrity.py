from hashlib import md5

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import data, source_manifest, storage
from app.main import app


def test_runtime_rechecks_vit_file_even_after_first_load(tmp_path, monkeypatch):
    filename = "H_Trail_1_at_1100_rpm.xlsx"
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    path = folder / filename
    path.write_bytes(b"original fixture")
    monkeypatch.setitem(source_manifest.TAPER_MD5, filename, md5(path.read_bytes()).hexdigest())
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(data, "_parse_taper_signal", lambda source: np.ones(data.TAPER_WINDOW_SIZE))

    assert len(data.load_taper_signal(filename)) == data.TAPER_WINDOW_SIZE
    path.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="MD5"):
        data.load_taper_signal(filename)


def test_tampered_vit_file_returns_data_unavailable_from_api(tmp_path, monkeypatch):
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    (folder / "H_Trail_2_at_1100_rpm.xlsx").write_bytes(b"wrong file")
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    client = TestClient(app)

    detail = client.get("/api/samples/case-d")
    assert detail.status_code == 503
    assert detail.json()["detail"]["code"] == "data_unavailable"
    analysis = client.post("/api/analyses", json={"sample_id": "case-d"})
    assert analysis.status_code == 503
    assert analysis.json()["detail"]["code"] == "data_unavailable"

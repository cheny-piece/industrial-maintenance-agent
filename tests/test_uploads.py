import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from openpyxl import Workbook

from app import storage, uploads
from app.main import app


def _csv_b64(values: np.ndarray, header: str = "time,x\n") -> str:
    lines = [header] + [f"{i / 12000:.6f},{v:.6f}\n" for i, v in enumerate(values)]
    return base64.b64encode("".join(lines).encode("utf-8")).decode("ascii")


def _xlsx_b64(values: np.ndarray) -> str:
    wb = Workbook()
    ws = wb.active
    ws.append(["time", "x"])
    for i, v in enumerate(values):
        ws.append([i / 12000, float(v)])
    buf = io.BytesIO()
    wb.save(buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_parse_waveform_csv_and_xlsx():
    signal = np.sin(np.linspace(0, 10, 200))
    parsed_csv = uploads.parse_waveform_bytes("demo.csv", base64.b64decode(_csv_b64(signal)), column="x")
    parsed_xlsx = uploads.parse_waveform_bytes("demo.xlsx", base64.b64decode(_xlsx_b64(signal)), column="x")
    assert parsed_csv.size == 200
    assert parsed_xlsx.size == 200
    assert np.allclose(parsed_csv, signal, atol=1e-5)


def test_parse_waveform_skips_multi_row_headers_and_time_column():
    wb = Workbook()
    ws = wb.active
    ws.append(["Time", "x", "y"])
    ws.append(["s", "g", "g"])
    signal = np.sin(np.linspace(0, 10, 100))
    for i, v in enumerate(signal):
        ws.append([i / 12800, float(v), float(v * 2)])
    buf = io.BytesIO()
    wb.save(buf)
    parsed = uploads.parse_waveform_bytes("F1_trail1_1100_rpm.xlsx", buf.getvalue())
    assert parsed.size == 100
    assert np.allclose(parsed, signal, atol=1e-5)


def test_upload_analyze_exploratory_and_review(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    monkeypatch.setattr(uploads, "search_for_question", lambda q: [
        {"chunk_id": "skf-p012-c01", "page_number": 12, "text": "Excessive vibration: inspect bearing fit."}
    ])
    monkeypatch.setattr(uploads, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)
    monkeypatch.setattr(uploads, "_request_upload_report", lambda q, det, sp, ev: (
        {"status": "exploratory", "observations": ["主频集中在高频段"], "possible_causes": [],
         "recommended_checks": [{"text": "检查轴承配合", "evidence_ids": ["skf-p012-c01"]}], "limitations": []},
        {"input_tokens": 12, "output_tokens": 10}, "test-model",
    ))

    t = np.arange(1200) / 12000.0
    sig = 0.5 * np.sin(2 * np.pi * 1500.0 * t)
    client = TestClient(app)
    resp = client.post("/api/uploads/analyze", json={
        "filename": "bearing.csv",
        "content_base64": _csv_b64(sig),
        "sample_rate_hz": 12000,
        "column": "x",
        "question": "振动偏高怎么排查？",
    })
    assert resp.status_code == 201
    body = resp.json()
    assert body["report"]["status"] == "exploratory"
    assert body["detection"]["is_anomaly"] is None
    assert body["spectral"]["dominant_freq_hz"] > 1000.0
    assert len(body["plot_points"]) > 0

    review = client.post(f"/api/analyses/{body['analysis_id']}/review",
                         json={"decision": "confirmed", "note": "已核对上传波形频谱与手册引用"})
    assert review.status_code == 201


def test_upload_with_baseline_normal_and_prohibited_question(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    monkeypatch.setattr(uploads, "search_for_question", lambda q: (_ for _ in ()).throw(AssertionError("must not retrieve")))
    monkeypatch.setattr(uploads, "_request_upload_report", lambda *a: (_ for _ in ()).throw(AssertionError("must not call llm")))

    healthy = 0.1 * np.sin(np.linspace(0, 20, 400))
    client = TestClient(app)
    normal_resp = client.post("/api/uploads/analyze", json={
        "filename": "test.csv",
        "content_base64": _csv_b64(healthy),
        "baseline_filename": "base.csv",
        "baseline_base64": _csv_b64(healthy),
        "sample_rate_hz": 12000,
        "column": "x",
    })
    assert normal_resp.status_code == 201
    assert normal_resp.json()["report"]["status"] == "normal"

    prohibited = client.post("/api/uploads/analyze", json={
        "filename": "test.csv",
        "content_base64": _csv_b64(healthy * 5),
        "sample_rate_hz": 12000,
        "column": "x",
        "question": "轴承剩余寿命还有多久？",
    })
    assert prohibited.status_code == 201
    assert prohibited.json()["report"]["status"] == "insufficient_evidence"

    bad = client.post("/api/uploads/analyze", json={
        "filename": "bad.txt",
        "content_base64": base64.b64encode(b"1,2,3").decode("ascii"),
    })
    assert bad.status_code == 400
    assert bad.json()["detail"]["code"] == "invalid_upload"


def test_upload_supports_preset_baseline_and_rejects_unknown_preset(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "analyses.db")
    monkeypatch.setattr(uploads, "taper_baseline", lambda: (0.20, 0.22))
    healthy = 0.1 * np.sin(np.linspace(0, 20, 400))
    client = TestClient(app)
    resp = client.post("/api/uploads/analyze", json={
        "filename": "vit_demo.csv",
        "content_base64": _csv_b64(healthy),
        "sample_rate_hz": 12800,
        "column": "x",
        "baseline_preset": "vit-1100rpm",
    })
    assert resp.status_code == 201
    assert resp.json()["report"]["status"] == "normal"
    assert resp.json()["detection"]["method_version"] == "upload-vs-vit-1100rpm-v1"

    bad_preset = client.post("/api/uploads/analyze", json={
        "filename": "vit_demo.csv",
        "content_base64": _csv_b64(healthy),
        "baseline_preset": "nonexistent",
    })
    assert bad_preset.status_code == 400

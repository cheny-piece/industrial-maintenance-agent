import numpy as np
from hashlib import md5
from openpyxl import Workbook

from app import data, source_manifest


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
    monkeypatch.setattr(data, "load_taper_window", lambda name, index: signals[name][index * rate:(index + 1) * rate])
    normal = data.detection(data.get_spec("case-d"))
    anomaly = data.detection(data.get_spec("case-e"))
    assert normal["method_version"] == "vit-1100rpm-x-centered-rms-v1"
    assert normal["unit"] == "g"
    assert not normal["is_anomaly"]
    assert anomaly["is_anomaly"]
    assert anomaly["rms_ratio"] > 2.5
    view = data.sample_view(data.get_spec("case-e"))
    assert view["source_file_id"] != "F1_trail2_1100_rpm.xlsx"
    assert view["source_md5"] == source_manifest.TAPER_MD5["F1_trail2_1100_rpm.xlsx"]
    assert view["source_url"] == source_manifest.TAPER_SOURCE_URL


def test_taper_window_reads_only_requested_offset(tmp_path, monkeypatch):
    filename = "H_Trail_2_at_1100_rpm.xlsx"
    folder = tmp_path / "vit-taper"
    folder.mkdir()
    path = folder / filename
    book = Workbook(write_only=True)
    sheet = book.create_sheet()
    sheet.append(["Time", "x"])
    sheet.append(["s", "g"])
    for index in range(8):
        sheet.append([index / 4, float(index + 1)])
    book.save(path)
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(data, "TAPER_WINDOW_SIZE", 4)
    monkeypatch.setitem(source_manifest.TAPER_MD5, filename, md5(path.read_bytes()).hexdigest())
    assert data.load_taper_window(filename, 1).tolist() == [5.0, 6.0, 7.0, 8.0]

"""Validate two trials per state at 1100 rpm from Zenodo 22109737."""

import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path

from openpyxl import load_workbook

from app.source_manifest import TAPER_MD5


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vit-taper"
OUT = ROOT / "logs" / "taper_data_validation.json"
SOURCE = "https://zenodo.org/records/22109737"
FILES = {
    "healthy_trial_1": ("H_Trail_1_at_1100_rpm.xlsx", TAPER_MD5["H_Trail_1_at_1100_rpm.xlsx"]),
    "healthy_trial_2": ("H_Trail_2_at_1100_rpm.xlsx", TAPER_MD5["H_Trail_2_at_1100_rpm.xlsx"]),
    "roller_fault_trial_1": ("F1_trail1_1100_rpm.xlsx", TAPER_MD5["F1_trail1_1100_rpm.xlsx"]),
    "roller_fault_trial_2": ("F1_trail2_1100_rpm.xlsx", TAPER_MD5["F1_trail2_1100_rpm.xlsx"]),
}
CROSS_SPEED_FILES = {
    "healthy_1300_trial_1": ("H_Trail_1_at_1300_rpm.xlsx", TAPER_MD5["H_Trail_1_at_1300_rpm.xlsx"]),
    "healthy_1300_trial_2": ("H_Trail_2_at_1300_rpm.xlsx", TAPER_MD5["H_Trail_2_at_1300_rpm.xlsx"]),
    "roller_fault_1300_trial_1": ("F1_trail1_1300_rpm.xlsx", TAPER_MD5["F1_trail1_1300_rpm.xlsx"]),
    "roller_fault_1300_trial_2": ("F1_trail2_1300_rpm.xlsx", TAPER_MD5["F1_trail2_1300_rpm.xlsx"]),
}
EXPECTED_STEP = 1 / 12800


def download_missing(files=FILES) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for filename, expected_md5 in files.values():
        path = RAW / filename
        if path.exists():
            continue
        temporary = path.with_suffix(".download")
        try:
            with urllib.request.urlopen(f"https://zenodo.org/api/records/22109737/files/{filename}/content", timeout=60) as response, temporary.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != expected_md5:
                raise ValueError(f"{filename} 与官方 MD5 不符")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def validate_one(label: str, filename: str, expected_md5: str) -> dict:
    path = RAW / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少 {filename}；请运行本脚本 --download")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != expected_md5:
        raise ValueError(f"{filename} 与官方 MD5 不符")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.active
        rows = sheet.iter_rows(values_only=True)
        headers = next(rows)
        units = next(rows)
        columns = {name: index for index, name in enumerate(headers) if name in ("Time", "x", "y", "z")}
        if set(columns) != {"Time", "x", "y", "z"} or units[columns["Time"]] != "s" or any(units[columns[name]] != "g" for name in ("x", "y", "z")):
            raise ValueError(f"{filename} 的时间/振动列或单位不符合预期")
        count = 0
        means = {name: 0.0 for name in ("x", "y", "z")}
        m2 = means.copy()
        first_time = last_time = previous = None
        bad_steps = 0
        for row in rows:
            values = {name: float(row[index]) for name, index in columns.items()}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{filename} 包含非有限数值")
            timestamp = values["Time"]
            if first_time is None:
                first_time = timestamp
            else:
                delta = timestamp - previous
                if delta <= 0:
                    raise ValueError(f"{filename} 时间未递增")
                bad_steps += abs(delta - EXPECTED_STEP) > 1e-6
            previous = last_time = timestamp
            count += 1
            for name in ("x", "y", "z"):
                delta = values[name] - means[name]
                means[name] += delta / count
                m2[name] += delta * (values[name] - means[name])
        if count < 12800 or bad_steps:
            raise ValueError(f"{filename} 样本不足或采样间隔不一致")
        return {"label": label, "file": filename, "md5": md5, "rows": count,
                "duration_s": last_time - first_time, "sample_rate_hz": 12800,
                "columns": list(headers), "units": list(units),
                "axis_mean_g": means, "axis_centered_rms_g": {name: math.sqrt(m2[name] / count) for name in m2}}
    finally:
        book.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download missing files from Zenodo")
    parser.add_argument("--cross-speed", action="store_true", help="also validate four 1300 rpm files")
    args = parser.parse_args()
    files = {**FILES, **CROSS_SPEED_FILES} if args.cross_speed else FILES
    if args.download:
        download_missing(files)
    results = [validate_one(label, *spec) for label, spec in files.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": SOURCE, "license": "CC BY 4.0", "speeds_rpm": [1100, 1300] if args.cross_speed else [1100], "files": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in results:
        print(item["label"], item["rows"], "rows", item["duration_s"], "s", item["axis_centered_rms_g"])
    print(OUT)


if __name__ == "__main__":
    main()

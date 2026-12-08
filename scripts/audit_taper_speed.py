"""Audit transfer of the 1100 rpm threshold to 1300 rpm recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from app.data import RAW_DIR, TAPER_WINDOW_SIZE, load_taper_signal, taper_baseline
from app.source_manifest import TAPER_MD5, verify_taper_file
from scripts.validate_taper_data import CROSS_SPEED_FILES, FILES, download_missing, validate_one


OUT = Path(__file__).resolve().parents[1] / "logs" / "taper_speed_audit.json"
DUPLICATE_1500 = "H_Trail_2_at_1500_rpm.xlsx"


def verify_duplicate_trial() -> bool:
    folder = RAW_DIR / "vit-taper"
    counterpart = folder / DUPLICATE_1500
    if not counterpart.is_file():
        raise FileNotFoundError(f"缺少 {DUPLICATE_1500}；请运行本脚本 --download 以核查跨转速重复文件")
    verify_taper_file(counterpart)
    return (folder / CROSS_SPEED_FILES["healthy_1300_trial_2"][0]).read_bytes() == counterpart.read_bytes()


def window_rms(filename: str) -> list[float]:
    values = load_taper_signal(filename)
    complete = len(values) // TAPER_WINDOW_SIZE
    windows = values[:complete * TAPER_WINDOW_SIZE].reshape(complete, TAPER_WINDOW_SIZE)
    centered = windows - windows.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(centered ** 2, axis=1)).tolist()


def recording_result(label: str, md5: str, levels: list[float], limit: float) -> dict:
    expected_condition = "healthy" if label.startswith("healthy") else "seeded_roller_fault"
    above = sum(value > limit for value in levels)
    alert = above > 0
    return {
        "recording": label,
        "source_md5": md5,
        "expected_condition": expected_condition,
        "window_count": len(levels),
        "centered_x_rms_g": levels,
        "above_1100_threshold": above,
        "recording_alert": alert,
        "recording_match": alert == (expected_condition == "seeded_roller_fault"),
    }


def audit() -> dict:
    validated = [validate_one(label, *spec) for label, spec in {**FILES, **CROSS_SPEED_FILES}.items()]
    duplicate_confirmed = verify_duplicate_trial()
    if not duplicate_confirmed:
        raise ValueError("1300/1500 rpm 健康第二试次的重复性与官方清单不符，停止跨速审计")
    _, limit_1100 = taper_baseline()
    recordings_1100 = []
    for label, (filename, md5) in FILES.items():
        levels = window_rms(filename)
        item = recording_result(label, md5, levels, limit_1100)
        item["role"] = "threshold_training" if label == "healthy_trial_1" else "held_out_recording"
        recordings_1100.append(item)
    recordings = []
    for label, (filename, md5) in CROSS_SPEED_FILES.items():
        if label == "healthy_1300_trial_2":
            continue
        levels = window_rms(filename)
        recordings.append(recording_result(label, md5, levels, limit_1100))
    healthy_holdout = next(item for item in recordings if item["recording"] == "healthy_1300_trial_1")
    fault_holdouts = [item for item in recordings if item["expected_condition"] == "seeded_roller_fault"]
    observed_failure = (healthy_holdout["above_1100_threshold"] > 0 or
                        any(item["above_1100_threshold"] < item["window_count"] for item in fault_holdouts))
    return {
        "source": "https://zenodo.org/records/22109737",
        "sampling_unit": "one complete one-second window; windows within one recording are correlated",
        "recording_rule": "one or more complete windows above the threshold triggers a recording alert",
        "1100_threshold_g": limit_1100,
        "held_out_1100_recordings": {
            "count": len(recordings_1100) - 1,
            "matches_expected_condition": sum(item["recording_match"] for item in recordings_1100 if item["role"] == "held_out_recording"),
        },
        "1300_recordings_with_1100_threshold": {
            "count": len(recordings),
            "matches_expected_condition": sum(item["recording_match"] for item in recordings),
        },
        "healthy_1300_holdout_recording": "healthy_1300_trial_1",
        "healthy_1300_holdout_false_alarms_with_1100_threshold": healthy_holdout["above_1100_threshold"],
        "healthy_1300_holdout_windows": healthy_holdout["window_count"],
        "excluded_recording": {
            "recording": "healthy_1300_trial_2",
            "duplicate_of": "healthy_1500_trial_2",
            "md5": TAPER_MD5[DUPLICATE_1500],
            "byte_identical": duplicate_confirmed,
            "reason": "identical files carry different speed labels; true speed cannot be inferred",
        },
        "cross_speed_transfer_assessment": "observed_failure" if observed_failure else "inconclusive",
        "validated_files": [{"recording": item["label"], "md5": item["md5"], "rows": item["rows"]} for item in validated],
        "recordings_1100": recordings_1100,
        "recordings_1300": recordings,
        "interpretation": "Descriptive data audit, not an estimate of field accuracy or independent-window performance.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download 1100/1300 rpm files and the 1500 rpm duplicate counterpart")
    args = parser.parse_args()
    if args.download:
        download_missing({**FILES, **CROSS_SPEED_FILES,
                          "healthy_1500_trial_2": (DUPLICATE_1500, TAPER_MD5[DUPLICATE_1500])})
    result = audit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("1100 threshold g", round(result["1100_threshold_g"], 5))
    for item in result["recordings_1100"]:
        print(item["recording"], item["above_1100_threshold"], "/", item["window_count"], "above threshold")
    print("1100 held-out recordings", result["held_out_1100_recordings"])
    print("1300 healthy holdout alarms", result["healthy_1300_holdout_false_alarms_with_1100_threshold"], "/", result["healthy_1300_holdout_windows"])
    print("1300 recordings with 1100 threshold", result["1300_recordings_with_1100_threshold"])
    print("cross_speed_transfer_assessment", result["cross_speed_transfer_assessment"])
    print(OUT)


if __name__ == "__main__":
    main()

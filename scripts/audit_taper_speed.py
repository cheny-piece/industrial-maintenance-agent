"""Audit transfer of the 1100 rpm threshold to 1300 rpm recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from app.data import TAPER_WINDOW_SIZE, load_taper_signal, taper_baseline
from scripts.validate_taper_data import CROSS_SPEED_FILES, FILES, download_missing, validate_one


OUT = Path(__file__).resolve().parents[1] / "logs" / "taper_speed_audit.json"


def window_rms(filename: str) -> list[float]:
    values = load_taper_signal(filename)
    complete = len(values) // TAPER_WINDOW_SIZE
    windows = values[:complete * TAPER_WINDOW_SIZE].reshape(complete, TAPER_WINDOW_SIZE)
    centered = windows - windows.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(centered ** 2, axis=1)).tolist()


def audit() -> dict:
    validated = [validate_one(label, *spec) for label, spec in {**FILES, **CROSS_SPEED_FILES}.items()]
    _, limit_1100 = taper_baseline()
    healthy_1300_train = window_rms(CROSS_SPEED_FILES["healthy_1300_trial_1"][0])
    limit_1300 = max(healthy_1300_train) * 1.1
    recordings_1100 = []
    for label, (filename, md5) in FILES.items():
        levels = window_rms(filename)
        recordings_1100.append({
            "recording": label,
            "source_md5": md5,
            "role": "threshold_training" if label == "healthy_trial_1" else "held_out_recording",
            "expected_condition": "healthy" if label.startswith("healthy") else "seeded_roller_fault",
            "window_count": len(levels),
            "centered_x_rms_g": levels,
            "above_1100_threshold": sum(value > limit_1100 for value in levels),
        })
    recordings = []
    for label, (filename, md5) in CROSS_SPEED_FILES.items():
        levels = window_rms(filename)
        recordings.append({
            "recording": label,
            "source_md5": md5,
            "expected_condition": "healthy" if label.startswith("healthy") else "seeded_roller_fault",
            "window_count": len(levels),
            "centered_x_rms_g": levels,
            "above_1100_threshold": sum(value > limit_1100 for value in levels),
            "above_1300_threshold": sum(value > limit_1300 for value in levels),
        })
    healthy_holdout = next(item for item in recordings if item["recording"] == "healthy_1300_trial_2")
    fault_holdouts = [item for item in recordings if item["expected_condition"] == "seeded_roller_fault"]
    transfer_sanity_pass = (healthy_holdout["above_1100_threshold"] == 0 and
                            all(item["above_1100_threshold"] == item["window_count"] for item in fault_holdouts))
    return {
        "source": "https://zenodo.org/records/22109737",
        "sampling_unit": "one complete one-second window; windows within one recording are correlated",
        "1100_threshold_g": limit_1100,
        "1300_threshold_g": limit_1300,
        "1300_threshold_training_recording": "healthy_1300_trial_1",
        "healthy_1300_holdout_false_alarms_with_1100_threshold": healthy_holdout["above_1100_threshold"],
        "healthy_1300_holdout_false_alarms_with_1300_threshold": healthy_holdout["above_1300_threshold"],
        "healthy_1300_holdout_windows": healthy_holdout["window_count"],
        "cross_speed_transfer_supported": transfer_sanity_pass,
        "validated_files": [{"recording": item["label"], "md5": item["md5"], "rows": item["rows"]} for item in validated],
        "recordings_1100": recordings_1100,
        "recordings_1300": recordings,
        "interpretation": "Descriptive data audit, not an estimate of field accuracy or independent-window performance.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download missing 1100 and 1300 rpm files")
    args = parser.parse_args()
    if args.download:
        download_missing({**FILES, **CROSS_SPEED_FILES})
    result = audit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("1100 threshold g", round(result["1100_threshold_g"], 5))
    for item in result["recordings_1100"]:
        print(item["recording"], item["above_1100_threshold"], "/", item["window_count"], "above threshold")
    print("1300 healthy holdout alarms", result["healthy_1300_holdout_false_alarms_with_1100_threshold"], "/", result["healthy_1300_holdout_windows"])
    print("cross_speed_transfer_supported", result["cross_speed_transfer_supported"])
    print(OUT)


if __name__ == "__main__":
    main()

"""Audit the redistributable Zenodo bearing feature dataset before modeling."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "raw" / "zenodo-bearing" / "Machines_Data.csv"
DEFAULT_OUT = ROOT / "logs" / "open_data_audit.json"
SOURCE_URL = "https://zenodo.org/records/16842422"
EXPECTED_MD5 = "8fc01208d8c8f13e05805c8dda11c94e"
FEATURES = ("V-RMS", "a-RMS", "a-Peak", "Crest", "Temperature")
LABELS = {
    "1": "recommended_grease",
    "2": "no_grease",
    "3": "over_greased",
    "4": "inner_race_fault",
    "5": "outer_race_fault",
    "6": "ball_fault",
    "7": "abrasive_particles",
}


def metric_quality_flags(metrics: dict) -> list[str]:
    """Check the source's stated Peak/RMS/Crest relationship, without guessing units."""
    rms = float(metrics["a-RMS"])
    peak = float(metrics["a-Peak"])
    crest = float(metrics["Crest"])
    flags = []
    if rms <= 0 or peak < 0:
        flags.append("invalid_acceleration_value")
    else:
        if peak < rms:
            flags.append("peak_below_rms")
        if abs(crest - peak / rms) / max(abs(crest), 1.0) > 0.2:
            flags.append("crest_ratio_mismatch")
    return flags


def audit(path: Path) -> dict:
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != EXPECTED_MD5:
        raise ValueError("CSV MD5 与 Zenodo 官方公布值不一致")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        expected = {"Bearing State"} | {name + suffix for name in FEATURES for suffix in ("", "_2", "_3")}
        if set(reader.fieldnames or []) != expected:
            raise ValueError("CSV 字段与预期不一致")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV 没有数据行")

    by_label = defaultdict(list)
    missing = 0
    shifted = 0
    boundaries = 0
    quality_counts = defaultdict(lambda: defaultdict(int))
    for index, row in enumerate(rows):
        if row["Bearing State"] not in LABELS:
            raise ValueError("CSV 包含未知轴承状态")
        missing += sum(value == "" for value in row.values())
        by_label[row["Bearing State"]].append(row)
        for flag in metric_quality_flags(row):
            quality_counts[row["Bearing State"]][flag] += 1
        if index + 1 < len(rows):
            next_row = rows[index + 1]
            shifted += all(row[name + "_2"] == next_row[name] for name in FEATURES)
            boundaries += row["Bearing State"] != next_row["Bearing State"]

    groups = []
    for label in sorted(by_label):
        group = by_label[label]
        groups.append({
            "label": label,
            "state": LABELS[label],
            "rows": len(group),
            "median_a_rms": statistics.median(float(row["a-RMS"]) for row in group),
            "median_temperature": statistics.median(float(row["Temperature"]) for row in group),
            "quality_flags": dict(quality_counts[label]),
        })
    return {
        "source": SOURCE_URL,
        "license": "CC BY 4.0",
        "md5": digest,
        "rows": len(rows),
        "columns": len(reader.fieldnames),
        "missing_cells": missing,
        "adjacent_shift_matches": shifted,
        "adjacent_pairs": len(rows) - 1,
        "label_boundaries": boundaries,
        "quality_flag_meaning": "按数据页所述 Crest=a-Peak/a-RMS 检查；字段单位或计算口径未明确时，这些是待核实问题而非证明原始数据错误。",
        "groups": groups,
        "assessment": "exploratory_only",
        "reason": "相邻行特征重叠且缺少设备/实验 ID；随机行切分会泄漏，不能据此声称泛化性能。",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = audit(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['rows']} rows, {len(result['groups'])} states, "
          f"{result['adjacent_shift_matches']}/{result['adjacent_pairs']} adjacent shift matches")
    print(args.output)


if __name__ == "__main__":
    main()

"""Representative, labeled feature rows for independent dataset exploration."""

import csv
import hashlib
import statistics
from functools import lru_cache

from scripts.evaluate_open_data import DEFAULT_CSV, EXPECTED_MD5, LABELS, SOURCE_URL, metric_quality_flags


METRICS = ("V-RMS", "a-RMS", "a-Peak", "Crest", "Temperature")


@lru_cache(maxsize=1)
def case_catalog() -> list[dict]:
    if not DEFAULT_CSV.is_file():
        raise FileNotFoundError("缺少 Zenodo CSV；请运行 python -m scripts.fetch_open_data")
    if hashlib.md5(DEFAULT_CSV.read_bytes()).hexdigest() != EXPECTED_MD5:
        raise ValueError("Zenodo CSV 校验失败；请重新下载官方文件")
    groups = {label: [] for label in LABELS}
    with DEFAULT_CSV.open(encoding="utf-8-sig", newline="") as source:
        for row_number, row in enumerate(csv.DictReader(source), start=2):
            label = row["Bearing State"]
            if label in groups:
                groups[label].append((row_number, row))
    if any(not rows for rows in groups.values()):
        raise ValueError("Zenodo CSV 缺少预期状态")
    cases = []
    for label, rows in groups.items():
        median = statistics.median(float(row["a-RMS"]) for _, row in rows)
        row_number, row = min(rows, key=lambda item: abs(float(item[1]["a-RMS"]) - median))
        cases.append({
            "case_id": "zenodo-case-" + hashlib.sha256(f"{EXPECTED_MD5}:{row_number}".encode()).hexdigest()[:12],
            "source": SOURCE_URL,
            "source_md5": EXPECTED_MD5,
            "source_row": row_number,
            "published_label": int(label),
            "published_state": LABELS[label],
            "label_group_rows": len(rows),
            "metrics": {name: float(row[name]) for name in METRICS},
            "quality_flags": metric_quality_flags(row),
            "selection": "该状态中 a-RMS 最接近中位数的记录；仅用于展示，不是独立实验。",
        })
    return cases


def get_case(case_id: str) -> dict:
    for case in case_catalog():
        if case["case_id"] == case_id:
            return case
    raise KeyError(case_id)

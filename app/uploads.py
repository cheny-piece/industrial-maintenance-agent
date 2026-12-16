"""Parse and analyze user-uploaded CSV/XLSX vibration waveforms."""

from __future__ import annotations

import base64
import csv
import io
import logging
import time
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import httpx
import numpy as np
from openpyxl import load_workbook

from app.data import baseline, centered_rms, plot_points, spectral_summary, taper_baseline
from app.llm_errors import chained_failure_detail, retryable
from app.retrieval import is_prohibited_query, search_for_question
from app.storage import save_analysis
from app.workflow import (
    CAUSAL_BOUNDARY,
    CITATION_SCOPE_BOUNDARY,
    DIAGNOSTIC_LIMITATION,
    _config,
    _insufficient,
)


logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_UPLOAD_QUESTION = "样本振动偏高，按手册应该优先排查哪些原因和检查项？"


def _is_float(text: str) -> bool:
    try:
        val = float(text)
        return np.isfinite(val)
    except (TypeError, ValueError):
        return False


PREFERRED_CHANNELS = ("x", "de", "vibration", "acc", "accel", "signal", "y", "z")
TIME_COLUMNS = ("time", "t", "timestamp", "index", "sample")


def _pick_column(headers: list[str] | None, rows: list[list[str]], column: str | None) -> int:
    if not rows:
        raise ValueError("上传文件中没有有效数据行")
    width = max(len(r) for r in rows)
    if column is not None and column.strip():
        col = column.strip()
        if headers and col in headers:
            return headers.index(col)
        if col.isdigit() and int(col) < width:
            return int(col)
        raise ValueError(f"未找到指定列：{col}")
    numeric_cols = [
        idx for idx in range(width)
        if (vals := [r[idx] for r in rows[:20] if idx < len(r) and str(r[idx]).strip() != ""])
        and all(_is_float(str(v).strip()) for v in vals)
    ]
    if not numeric_cols:
        raise ValueError("未找到全为数值的振动列")
    if headers:
        lowered = [h.lower() for h in headers]
        for pref in PREFERRED_CHANNELS:
            if pref in lowered and lowered.index(pref) in numeric_cols:
                return lowered.index(pref)
        for idx in numeric_cols:
            if idx < len(lowered) and lowered[idx] not in TIME_COLUMNS:
                return idx
    return numeric_cols[0]


def parse_waveform_bytes(filename: str, raw: bytes, column: str | None = None) -> np.ndarray:
    """Parse a 1D finite numeric vibration array from CSV or XLSX bytes."""
    if not raw:
        raise ValueError("上传文件为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("上传文件超过 10 MB 限制")
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "csv":
        text = None
        for enc in ("utf-8-sig", "gbk", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("无法解码 CSV 文件编码")
        all_rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    elif suffix == "xlsx":
        wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        try:
            ws = wb.active
            all_rows = [
                ["" if v is None else str(v) for v in row]
                for row in ws.iter_rows(values_only=True)
                if any(v is not None and str(v).strip() != "" for v in row)
            ]
        finally:
            wb.close()
    else:
        raise ValueError("仅支持 .csv 或 .xlsx 格式文件")

    if not all_rows:
        raise ValueError("上传文件不包含数据")
    start_idx = next(
        (
            i for i, row in enumerate(all_rows)
            if (cells := [str(c).strip() for c in row if str(c).strip() != ""])
            and all(_is_float(c) for c in cells)
        ),
        None,
    )
    if start_idx is None:
        raise ValueError("未找到有效的数值数据行")
    headers = [str(c).strip() for c in all_rows[0]] if start_idx > 0 else None
    data_rows = all_rows[start_idx:]
    col_idx = _pick_column(headers, data_rows, column)

    values = []
    for row in data_rows:
        if col_idx >= len(row):
            continue
        cell = str(row[col_idx]).strip()
        if not cell:
            continue
        if not _is_float(cell):
            raise ValueError(f"振动列包含非数值内容：{cell}")
        values.append(float(cell))

    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 64 or not np.isfinite(arr).all():
        raise ValueError("有效振动采样点不足 64 个或包含非有限数值")
    return arr


def _request_upload_report(question: str, detection: dict, spectral: dict, evidence: list[dict]) -> tuple[dict, dict, str]:
    key = _config("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    model = _config("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _config("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    mode = "anomaly" if detection["is_anomaly"] is True else "exploratory"
    trimmed = [{"chunk_id": e["chunk_id"], "page_number": e["page_number"], "text": e["text"]} for e in evidence]
    prompt = {
        "question": question,
        "detection": detection,
        "spectral_summary": spectral,
        "manual_evidence": trimmed,
    }
    system = (
        f"你是轴承维护辅助分析员。仅依据提供的数据和手册片段，用中文输出 JSON 对象。不要断言确定根因，不要编造引用。"
        f"格式：status='{mode}'或'insufficient_evidence'；observations 为字符串列表；possible_causes 和 recommended_checks "
        f"为对象列表，每项含 text 与 evidence_ids（从给定 chunk_id 选择）；limitations 为字符串列表。"
        f"可能原因最多 3 项，检查建议最多 3 项，优先给可操作的检查。每项都必须有引用；证据不足时返回 insufficient_evidence 和空列表。"
        + CAUSAL_BOUNDARY + CITATION_SCOPE_BOUNDARY
    )
    with httpx.Client(timeout=45) as client:
        response = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": [{"role": "system", "content": system},
                                                {"role": "user", "content": json_dumps(prompt)}],
                  "response_format": {"type": "json_object"}},
        )
        response.raise_for_status()
        body = response.json()
    import json
    report = json.loads(body["choices"][0]["message"]["content"])
    usage = body.get("usage") or {}
    return report, {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}, model


def json_dumps(obj: dict) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


def analyze_uploaded_waveform(
    filename: str,
    content_base64: str,
    sample_rate_hz: int = 12000,
    column: str | None = None,
    question: str | None = None,
    baseline_filename: str | None = None,
    baseline_base64: str | None = None,
    baseline_preset: str | None = None,
) -> dict:
    """Decode uploaded CSV/XLSX waveform, compute metrics, retrieve SKF evidence, and generate report."""
    if not (100 <= sample_rate_hz <= 200_000):
        raise ValueError("采样率应在 100 到 200000 Hz 之间")
    try:
        raw = base64.b64decode(content_base64, validate=True)
    except Exception as exc:
        raise ValueError("目标文件 Base64 编码无效") from exc
    signal = parse_waveform_bytes(filename, raw, column=column)
    window = signal[:sample_rate_hz] if signal.size >= sample_rate_hz else signal
    rms_val = centered_rms(window)
    spectral = spectral_summary(window, sample_rate_hz)
    pts = plot_points(window, sample_rate_hz)

    baseline_rms = None
    threshold_ratio = None
    rms_ratio = None
    is_anomaly = None
    method_version = "upload-no-baseline-v1"
    if baseline_preset == "vit-1100rpm":
        baseline_rms, limit = taper_baseline()
        rms_ratio = rms_val / baseline_rms
        threshold_ratio = limit / baseline_rms
        is_anomaly = rms_val > limit
        method_version = "upload-vs-vit-1100rpm-v1"
    elif baseline_preset == "cwru-0hp":
        baseline_rms, limit = baseline()
        rms_ratio = rms_val / baseline_rms
        threshold_ratio = limit / baseline_rms
        is_anomaly = rms_val > limit
        method_version = "upload-vs-cwru-0hp-v1"
    elif baseline_preset and baseline_preset != "custom":
        raise ValueError(f"未知的参考基线：{baseline_preset}")
    elif baseline_base64 and baseline_filename:
        try:
            b_raw = base64.b64decode(baseline_base64, validate=True)
        except Exception as exc:
            raise ValueError("基线文件 Base64 编码无效") from exc
        b_signal = parse_waveform_bytes(baseline_filename, b_raw, column=column)
        if b_signal.size >= sample_rate_hz * 2:
            n_win = b_signal.size // sample_rate_hz
            windows = b_signal[: n_win * sample_rate_hz].reshape(n_win, sample_rate_hz)
            levels = np.sqrt(np.mean((windows - windows.mean(axis=1, keepdims=True)) ** 2, axis=1))
            baseline_rms = float(np.median(levels))
            limit = float(np.max(levels) * 1.1)
        else:
            b_win = b_signal[:sample_rate_hz] if b_signal.size >= sample_rate_hz else b_signal
            baseline_rms = centered_rms(b_win)
            limit = baseline_rms * 1.1
        if baseline_rms <= 0 or limit <= 0:
            raise ValueError("健康基线振动为零，无法建立阈值")
        rms_ratio = rms_val / baseline_rms
        threshold_ratio = limit / baseline_rms
        is_anomaly = rms_val > limit
        method_version = "upload-centered-rms-v1"

    detection = {
        "rms": rms_val,
        "baseline_rms": baseline_rms,
        "rms_ratio": rms_ratio,
        "threshold_ratio": threshold_ratio,
        "is_anomaly": is_anomaly,
        "method_version": method_version,
        "unit": None,
        "rpm": None,
        "channel": column or "auto",
    }

    q = (question or "").strip() or DEFAULT_UPLOAD_QUESTION
    analysis_id = str(uuid4())
    started = time.monotonic()
    created_at = datetime.now(timezone.utc).isoformat()
    source = {
        "source_name": f"用户上传：{filename}",
        "source_url": None,
        "source_md5": None,
        "source_file_id": sha256(raw).hexdigest()[:12],
        "values_sha256": sha256(window.tobytes()).hexdigest(),
        "sample_rate_hz": sample_rate_hz,
        "channel": column or "auto",
        "window_index": 0,
        "rpm": None,
    }

    evidence: list[dict] = []
    model_id = None
    token_usage = {"input_tokens": 0, "output_tokens": 0}
    run_status = "completed"
    error_code = None
    error_detail = None

    try:
        if is_prohibited_query(q):
            report = _insufficient("自定义问题超出能力边界（现有指标与手册不能评估剩余寿命或确定故障根因）。", detection)
        elif is_anomaly is False:
            report = {
                "status": "normal",
                "observations": [f"去均值 RMS 为 {rms_val:.5f}，低于上传健康基线阈值。"],
                "possible_causes": [],
                "recommended_checks": [],
                "limitations": ["仅依据本次上传窗口与参考基线判断，不能证明设备无其他故障。"],
            }
        else:
            evidence = search_for_question(q)
            if not evidence:
                report = _insufficient("当前提问未检索到满足门槛的 SKF 手册证据，不能生成排查结论。", detection)
            else:
                if not _config("DEEPSEEK_API_KEY"):
                    raise RuntimeError("missing_api_key")
                last_error = None
                raw_report = None
                for _ in range(2):
                    try:
                        raw_report, token_usage, model_id = _request_upload_report(q, detection, spectral, evidence)
                        break
                    except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                        last_error = exc
                        if not retryable(exc):
                            break
                if raw_report is None:
                    raise RuntimeError("llm_failed") from last_error
                allowed = {e["chunk_id"] for e in evidence}
                expected_status = "anomaly" if is_anomaly is True else "exploratory"
                if raw_report.get("status") not in (expected_status, "insufficient_evidence"):
                    raise ValueError("invalid status")
                for key in ("observations", "limitations", "possible_causes", "recommended_checks"):
                    if not isinstance(raw_report.get(key), list):
                        raise ValueError("invalid report field")
                for key in ("possible_causes", "recommended_checks"):
                    raw_report[key] = raw_report[key][:3]
                    for item in raw_report[key]:
                        ids = item.get("evidence_ids")
                        if not isinstance(item.get("text"), str) or not ids or not set(ids) <= allowed:
                            raise ValueError("unsupported citation")
                if DIAGNOSTIC_LIMITATION not in raw_report["limitations"]:
                    raw_report["limitations"].append(DIAGNOSTIC_LIMITATION)
                if is_anomaly is None:
                    raw_report["limitations"].append("未提供健康基线文件，本次仅作频谱与手册探索性分析，不作异常定性。")
                report = raw_report
    except Exception as exc:
        logger.warning("upload analysis %s failed: %s", analysis_id, type(exc).__name__)
        report = None
        run_status = "failed"
        error_detail = chained_failure_detail(exc)
        if str(exc) == "missing_api_key":
            error_code = "missing_api_key"
        elif str(exc) == "llm_failed":
            error_code = "llm_failed"
        elif isinstance(exc, (FileNotFoundError, ValueError)):
            error_code = "index_unavailable" if "index" in str(exc) or "chunks.json" in str(exc) else "analysis_failed"
        else:
            error_code = "analysis_failed"

    record = {
        "analysis_id": analysis_id,
        "sample_id": f"upload:{filename}",
        "input_kind": "uploaded_waveform",
        "question": q,
        "source": source,
        "run_status": run_status,
        "detection": detection,
        "spectral": spectral,
        "evidence": evidence,
        "report": report,
        "error_code": error_code,
        "error_detail": error_detail,
        "created_at": created_at,
        "model_id": model_id,
        "latency_ms": round((time.monotonic() - started) * 1000),
        "token_usage": token_usage,
    }
    save_analysis(record)
    return {**record, "plot_points": pts, "duration_s": round(window.size / sample_rate_hz, 4)}

"""Bounded LangGraph workflow for one bearing analysis."""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from app.data import SAMPLE_RATE_HZ, TAPER_RATE_HZ, TaperSpec, detection, get_spec, get_window, sample_view, spectral_summary
from app.llm_errors import chained_failure_detail, retryable
from app.retrieval import is_prohibited_query, search_for_question, search_vibration
from app.storage import save_analysis


ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
DIAGNOSTIC_LIMITATION = "仅凭本实验窗口的振动 RMS 和手册片段，不能确定故障根因、故障部位或剩余寿命；建议仅供人工排查。"
CAUSAL_BOUNDARY = "手册表格的标题和子项只表示排查分类；不要将相邻条目改写成手册未明示的因果链。尤其不要说金属间接触导致滚动体滑动；应写为检查滚动体滑动及金属间接触迹象。"
CITATION_SCOPE_BOUNDARY = "每条可能原因和检查建议的全部具体动作与附加条件，都必须由该条引用的手册片段直接支持。载荷、转速等尚缺的信息若只用于解释分析限制，应放在 limitations，不得附在仅引用 Table 1c 的操作建议后。"


class AgentState(TypedDict, total=False):
    sample_id: str
    question: str
    detection: dict
    spectral: dict
    evidence: list
    report: dict
    error_code: str
    model_id: str
    token_usage: dict


def _config(name: str, default: str = "") -> str:
    if name in os.environ:
        return os.environ[name]
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"').strip("'")
    return default


def _normal_report(result: dict) -> dict:
    return {
        "status": "normal",
        "observations": [f"RMS 为 {result['rms']:.5f}，低于本演示基线阈值。"],
        "possible_causes": [],
        "recommended_checks": [],
        "limitations": ["仅依据本实验样例的 RMS 判断，不能证明设备没有其他故障。"],
    }


def _insufficient(reason: str, result: dict = None) -> dict:
    return {
        "status": "insufficient_evidence",
        "observations": [f"RMS 为 {result['rms']:.5f}，高于本演示基线阈值。"] if result and result["is_anomaly"] else [],
        "possible_causes": [],
        "recommended_checks": [],
        "limitations": [reason],
    }


def detect(state: AgentState) -> dict:
    spec = get_spec(state["sample_id"])
    result = detection(spec)
    rate = TAPER_RATE_HZ if isinstance(spec, TaperSpec) else SAMPLE_RATE_HZ
    return {"detection": result, "spectral": spectral_summary(get_window(spec), rate)}


def route_after_detect(state: AgentState) -> str:
    spec = get_spec(state["sample_id"])
    if is_prohibited_query(state["question"]):
        return "insufficient"
    if not state["detection"]["is_anomaly"]:
        return "normal" if state["question"] == spec.default_question else "insufficient"
    return "retrieve"


def normal(state: AgentState) -> dict:
    return {"report": _normal_report(state["detection"]), "evidence": [], "token_usage": {"input_tokens": 0, "output_tokens": 0}}


def retrieve(state: AgentState) -> dict:
    spec = get_spec(state["sample_id"])
    if state["question"] == spec.default_question:
        return {"evidence": search_vibration()}
    return {"evidence": search_for_question(state["question"])}


def route_after_retrieve(state: AgentState) -> str:
    if not state["evidence"]:
        return "insufficient"
    # The available RMS and handbook cannot establish an exact root cause or RUL.
    question = state["question"]
    if any(term in question for term in ("剩余寿命", "确定故障根因", "exact root cause", "remaining useful life")):
        return "insufficient"
    return "generate"


def insufficient(state: AgentState) -> dict:
    spec = get_spec(state["sample_id"])
    if is_prohibited_query(state["question"]):
        reason = "自定义问题超出能力边界（现有振动指标与手册不能评估剩余寿命或确定故障根因）。"
    elif state["question"] != spec.default_question:
        reason = "自定义问题未检索到满足门槛的手册证据，或当前样例未检出振动异常，不能生成排查结论。"
    else:
        reason = "现有振动指标与手册不能确定具体根因或剩余寿命；需要进一步检测。"
    return {"report": _insufficient(reason, state["detection"]), "evidence": [],
            "token_usage": {"input_tokens": 0, "output_tokens": 0}}


def _request_report(state: AgentState) -> tuple[dict, dict, str]:
    key = _config("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    model = _config("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _config("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    evidence = [{"chunk_id": e["chunk_id"], "page_number": e["page_number"], "text": e["text"]} for e in state["evidence"]]
    prompt = {
        "question": state["question"],
        "detection": state["detection"],
        "spectral_summary": state.get("spectral"),
        "manual_evidence": evidence,
    }
    messages = [
        {"role": "system", "content": "你是轴承维护辅助分析员。仅依据提供的数据和手册片段，用中文输出 JSON 对象。不要断言确定根因，不要编造引用。格式：status='anomaly'或'insufficient_evidence'；observations 为字符串列表；possible_causes 和 recommended_checks 为对象列表，每项含 text 与 evidence_ids（从给定 chunk_id 选择）；limitations 为字符串列表。可能原因最多 3 项，检查建议最多 3 项，优先给可操作的检查。必须区分手册中不同症状的表格：只能把明确属于 Excessive vibration levels / Table 1c 的条目列为振动可能原因，不得把 Excessive temperature / Table 1a 或 Excessive noise / Table 1b 的条目混入。每项都必须有引用；证据不能支持时返回 insufficient_evidence 和空列表。"},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    messages[0]["content"] += CAUSAL_BOUNDARY + CITATION_SCOPE_BOUNDARY
    with httpx.Client(timeout=45) as client:
        response = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "response_format": {"type": "json_object"}},
        )
        response.raise_for_status()
        body = response.json()
    report = json.loads(body["choices"][0]["message"]["content"])
    usage = body.get("usage") or {}
    return report, {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}, model


def generate(state: AgentState) -> dict:
    if not _config("DEEPSEEK_API_KEY"):
        raise RuntimeError("missing_api_key")
    last_error = None
    for _ in range(2):
        try:
            report, usage, model = _request_report(state)
            return {"report": report, "token_usage": usage, "model_id": model}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            last_error = exc
            if not retryable(exc):
                break
    logger.warning("DeepSeek generation failed after retry: %s", type(last_error).__name__)
    raise RuntimeError("llm_failed") from last_error


def verify(state: AgentState) -> dict:
    report = state["report"]
    allowed = {item["chunk_id"] for item in state["evidence"]}
    try:
        if report["status"] not in ("anomaly", "insufficient_evidence"):
            raise ValueError("invalid status")
        if report["status"] == "anomaly" and not state["detection"]["is_anomaly"]:
            raise ValueError("anomaly conflicts with measured RMS")
        for key in ("observations", "limitations", "possible_causes", "recommended_checks"):
            if not isinstance(report[key], list):
                raise ValueError("invalid report field")
        for key in ("possible_causes", "recommended_checks"):
            if len(report[key]) > 3:
                report[key] = report[key][:3]
            for item in report[key]:
                ids = item["evidence_ids"]
                if not isinstance(item["text"], str) or not ids or not set(ids) <= allowed:
                    raise ValueError("unsupported citation")
                if "金属间接触导致滚动体滑动" in item["text"]:
                    raise ValueError("unsupported causal direction")
        if report["status"] == "insufficient_evidence" and (report["possible_causes"] or report["recommended_checks"]):
            raise ValueError("insufficient evidence has conclusions")
        if DIAGNOSTIC_LIMITATION not in report["limitations"]:
            report["limitations"].append(DIAGNOSTIC_LIMITATION)
    except (KeyError, TypeError, ValueError) as exc:
        return {"report": _insufficient(f"模型报告引用或格式校验未通过：{exc}", state.get("detection"))}
    return {"report": report}


builder = StateGraph(AgentState)
builder.add_node("detect", detect)
builder.add_node("normal", normal)
builder.add_node("retrieve", retrieve)
builder.add_node("insufficient", insufficient)
builder.add_node("generate", generate)
builder.add_node("verify", verify)
builder.add_edge(START, "detect")
builder.add_conditional_edges("detect", route_after_detect, {"normal": "normal", "retrieve": "retrieve", "insufficient": "insufficient"})
builder.add_edge("normal", END)
builder.add_conditional_edges("retrieve", route_after_retrieve, {"insufficient": "insufficient", "generate": "generate"})
builder.add_edge("insufficient", END)
builder.add_edge("generate", "verify")
builder.add_edge("verify", END)
graph = builder.compile()


def run_analysis(sample_id: str, question: str) -> dict:
    analysis_id = str(uuid4())
    started = time.monotonic()
    created_at = datetime.now(timezone.utc).isoformat()
    source = None
    error_detail = None
    try:
        source_view = sample_view(get_spec(sample_id))
        source = {key: source_view[key] for key in (
            "source_name", "source_url", "source_md5", "source_file_id", "values_sha256", "sample_rate_hz",
            "channel", "window_index", "rpm",
        )}
        state = graph.invoke({"sample_id": sample_id, "question": question})
        run_status, error_code = "completed", None
    except Exception as exc:
        logger.warning("analysis %s failed: %s", analysis_id, type(exc).__name__)
        state = {"detection": None, "evidence": [], "report": None, "token_usage": {"input_tokens": 0, "output_tokens": 0}}
        run_status = "failed"
        error_detail = chained_failure_detail(exc)
        if str(exc) == "missing_api_key":
            error_code = "missing_api_key"
        elif str(exc) == "llm_failed":
            error_code = "llm_failed"
        elif isinstance(exc, (FileNotFoundError, ValueError)):
            error_code = "index_unavailable" if "index" in str(exc) or "chunks.json" in str(exc) else "data_unavailable"
        else:
            error_code = "analysis_failed"
    record = {
        "analysis_id": analysis_id,
        "sample_id": sample_id,
        "question": question,
        "source": source,
        "run_status": run_status,
        "detection": state.get("detection"),
        "spectral": state.get("spectral"),
        "evidence": state.get("evidence", []),
        "report": state.get("report"),
        "error_code": error_code,
        "error_detail": error_detail,
        "created_at": created_at,
        "model_id": state.get("model_id"),
        "latency_ms": round((time.monotonic() - started) * 1000),
        "token_usage": state.get("token_usage", {"input_tokens": 0, "output_tokens": 0}),
    }
    save_analysis(record)
    return record

"""Label-blind, exploratory LangGraph analysis of Zenodo feature rows."""

import json
import time
from datetime import datetime, timezone
from typing import TypedDict
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from app.open_cases import get_case
from app.llm_errors import chained_failure_detail, retryable
from app.retrieval import search_vibration
from app.storage import save_analysis
from app.workflow import _config
from scripts.evaluate_open_data import metric_quality_flags


class FeatureState(TypedDict, total=False):
    case_id: str
    metrics: dict
    evidence: list
    report: dict
    model_id: str
    token_usage: dict


def load_metrics(state: FeatureState) -> dict:
    # The published fault label is deliberately excluded from model input.
    return {"metrics": get_case(state["case_id"])["metrics"]}


def route_after_metrics(state: FeatureState) -> str:
    return "quality_hold" if metric_quality_flags(state["metrics"]) else "retrieve"


def quality_hold(state: FeatureState) -> dict:
    flags = metric_quality_flags(state["metrics"])
    return {"evidence": [], "report": {"status": "insufficient_evidence",
            "observations": ["已读取公开指标记录；加速度峰值、RMS 与 Crest 的定义或数值关系需要核实。"],
            "possible_causes": [], "recommended_checks": [],
            "limitations": ["数据质量待核实：" + "、".join(flags) + "。请确认单位、采集频段和计算口径后再分析。"]},
            "token_usage": {"input_tokens": 0, "output_tokens": 0}}


def retrieve(state: FeatureState) -> dict:
    return {"evidence": search_vibration()}


def generate(state: FeatureState) -> dict:
    key = _config("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("missing_api_key")
    model = _config("DEEPSEEK_MODEL", "deepseek-flash")
    base_url = _config("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    evidence = [{"chunk_id": x["chunk_id"], "page_number": x["page_number"], "text": x["text"]} for x in state["evidence"]]
    messages = [
        {"role": "system", "content": "你是轴承维护辅助分析员。输入只有一条轴承振动指标记录，没有原始波形、正常基线、工况和故障标签。仅依据指标与手册证据，用中文返回 JSON 对象，字段为 status='exploratory'、observations 字符串列表、possible_causes 和 recommended_checks 对象列表、limitations 字符串列表。每个原因和检查对象含 text 与 evidence_ids，引用给出的 chunk_id。原因和检查各最多 3 项。不得宣称已检测到异常、确定故障部位/根因、剩余寿命或指标阈值；不能从数值大小直接推出温度异常或润滑状态。手册条目只作为待检查方向；没有支持的内容留空。"},
        {"role": "user", "content": json.dumps({"metrics": state["metrics"], "manual_evidence": evidence}, ensure_ascii=False)},
    ]
    last_error = None
    for _ in range(2):
        try:
            with httpx.Client(timeout=45) as client:
                response = client.post(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": model, "messages": messages, "response_format": {"type": "json_object"}})
                response.raise_for_status()
                body = response.json()
            report = json.loads(body["choices"][0]["message"]["content"])
            usage = body.get("usage") or {}
            return {"report": report, "model_id": model, "token_usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            if not retryable(exc):
                break
    raise RuntimeError("llm_failed") from last_error


def verify(state: FeatureState) -> dict:
    report = state["report"]
    allowed = {x["chunk_id"] for x in state["evidence"]}
    try:
        if report["status"] != "exploratory":
            raise ValueError("invalid status")
        for field in ("observations", "possible_causes", "recommended_checks", "limitations"):
            if not isinstance(report[field], list):
                raise ValueError("invalid field")
        for field in ("possible_causes", "recommended_checks"):
            if len(report[field]) > 3:
                raise ValueError("too many claims")
            for item in report[field]:
                if not isinstance(item["text"], str) or not item["text"].strip() or not item["evidence_ids"] or not set(item["evidence_ids"]) <= allowed:
                    raise ValueError("unsupported claim")
    except (KeyError, TypeError, ValueError):
        return {"report": {"status": "insufficient_evidence", "observations": ["已读取指标记录，但报告校验未通过。"], "possible_causes": [], "recommended_checks": [], "limitations": ["模型输出格式或引用无效，需人工检查。"]}}
    return {"report": report}


builder = StateGraph(FeatureState)
builder.add_node("load_metrics", load_metrics)
builder.add_node("quality_hold", quality_hold)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_node("verify", verify)
builder.add_edge(START, "load_metrics")
builder.add_conditional_edges("load_metrics", route_after_metrics, {"quality_hold": "quality_hold", "retrieve": "retrieve"})
builder.add_edge("quality_hold", END)
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "verify")
builder.add_edge("verify", END)
graph = builder.compile()


def run_feature_analysis(case_id: str) -> dict:
    source_case = get_case(case_id)
    analysis_id = str(uuid4())
    started = time.monotonic()
    created_at = datetime.now(timezone.utc).isoformat()
    error_detail = None
    try:
        state = graph.invoke({"case_id": case_id})
        run_status, error_code = "completed", None
    except Exception as exc:
        error_detail = chained_failure_detail(exc)
        state = {"metrics": None, "evidence": [], "report": None, "token_usage": {"input_tokens": 0, "output_tokens": 0}}
        run_status = "failed"
        error_code = "missing_api_key" if str(exc) == "missing_api_key" else "llm_failed" if str(exc) == "llm_failed" else "analysis_failed"
    record = {
        "analysis_id": analysis_id,
        "sample_id": case_id,
        "input_kind": "feature_metrics",
        "source": source_case["source"],
        "source_row": source_case["source_row"],
        "source_md5": source_case["source_md5"],
        "question": "这条指标记录提示哪些需要进一步检查的方向？",
        "run_status": run_status,
        "metrics": state.get("metrics"),
        "detection": None,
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

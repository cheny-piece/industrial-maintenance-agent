"""FastAPI entry point for sample inspection."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import data
from app.data import SAMPLES, TaperSpec, get_spec, sample_view
from app.open_cases import case_catalog, get_case
from app.feature_workflow import run_feature_analysis
from app.retrieval import search_vibration
from app.storage import read_analysis, save_review
from app.uploads import analyze_uploaded_waveform
from app.workflow import run_analysis


app = FastAPI(title="Industrial Maintenance Agent", version="0.1.0")
WEB_PATH = Path(__file__).resolve().parents[1] / "web" / "index.html"


class AnalysisRequest(BaseModel):
    sample_id: str
    question: Optional[str] = Field(default=None, max_length=300)


class ReviewRequest(BaseModel):
    decision: str
    note: Optional[str] = Field(default=None, max_length=1000)


class UploadAnalysisRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)
    sample_rate_hz: int = Field(default=12000, ge=100, le=200000)
    column: Optional[str] = Field(default=None, max_length=100)
    question: Optional[str] = Field(default=None, max_length=300)
    baseline_filename: Optional[str] = Field(default=None, max_length=255)
    baseline_base64: Optional[str] = Field(default=None)
    baseline_preset: Optional[str] = Field(default=None, max_length=64)


@app.get("/")
def index():
    return FileResponse(WEB_PATH)


def data_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail={"code": "data_unavailable", "message": str(exc)})


@app.get("/api/samples")
def list_samples() -> list[dict]:
    try:
        available = []
        for spec in SAMPLES:
            if isinstance(spec, TaperSpec):
                folder = data.RAW_DIR / "vit-taper"
                ready = ((folder / spec.source_file_id).is_file() and
                         (folder / "H_Trail_1_at_1100_rpm.xlsx").is_file())
            else:
                ready = ((data.RAW_DIR / f"{spec.source_file_id}.mat").is_file() and
                         (data.RAW_DIR / "97.mat").is_file())
            if ready:
                available.append({"sample_id": spec.sample_id, "default_question": spec.default_question})
        return available
    except (FileNotFoundError, ValueError) as exc:
        raise data_error(exc) from exc


@app.get("/api/samples/{sample_id}")
def read_sample(sample_id: str) -> dict:
    try:
        spec = get_spec(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "sample_not_found", "message": sample_id}) from exc
    try:
        return sample_view(spec, include_plot=True)
    except (FileNotFoundError, ValueError) as exc:
        raise data_error(exc) from exc


@app.get("/api/open-cases")
def list_open_cases() -> list[dict]:
    try:
        public = [{key: value for key, value in case.items()
                   if key not in ("published_label", "published_state", "label_group_rows")}
                  for case in case_catalog()]
        return sorted(public, key=lambda case: case["case_id"])
    except (FileNotFoundError, ValueError) as exc:
        raise data_error(exc) from exc


@app.get("/api/open-cases/{case_id}/label")
def read_open_case_label(case_id: str, analysis_id: str) -> dict:
    try:
        case = get_case(case_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "case_not_found", "message": case_id}) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise data_error(exc) from exc
    analysis = read_analysis(analysis_id)
    if (analysis is None or analysis.get("sample_id") != case_id
            or analysis.get("input_kind") != "feature_metrics" or not analysis.get("review")):
        raise HTTPException(status_code=403, detail={"code": "review_required", "message": "请先复核该案例的分析"})
    return {"published_label": case["published_label"], "published_state": case["published_state"]}


@app.post("/api/open-cases/{case_id}/analyses", status_code=201)
def create_open_case_analysis(case_id: str):
    try:
        get_case(case_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "case_not_found", "message": case_id}) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise data_error(exc) from exc
    try:
        result = run_feature_analysis(case_id)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail={"code": "storage_failed", "message": "分析记录保存失败"}) from exc
    if result["run_status"] == "failed":
        status = 503 if result["error_code"] == "missing_api_key" else 502
        raise HTTPException(status_code=status, detail={"code": result["error_code"], "message": "指标分析暂时不可用", "analysis_id": result["analysis_id"]})
    return result


@app.get("/api/evidence/vibration")
def read_vibration_evidence() -> list[dict]:
    try:
        return search_vibration()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail={"code": "index_unavailable", "message": str(exc)}) from exc


@app.post("/api/analyses", status_code=201)
def create_analysis(request: AnalysisRequest):
    try:
        spec = get_spec(request.sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_sample", "message": request.sample_id}) from exc
    question = request.question.strip() if request.question is not None else spec.default_question
    if not question:
        raise HTTPException(status_code=400, detail={"code": "invalid_question", "message": "问题不能为空"})
    try:
        result = run_analysis(request.sample_id, question)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail={"code": "storage_failed", "message": "分析记录保存失败"}) from exc
    if result["run_status"] == "failed":
        status = 503 if result["error_code"] in ("data_unavailable", "index_unavailable", "missing_api_key") else 502
        message = "请在本地 .env 配置 DEEPSEEK_API_KEY" if result["error_code"] == "missing_api_key" else "分析暂时不可用"
        raise HTTPException(status_code=status, detail={"code": result["error_code"], "message": message, "analysis_id": result["analysis_id"]})
    return result


@app.post("/api/uploads/analyze", status_code=201)
def create_upload_analysis(request: UploadAnalysisRequest):
    try:
        result = analyze_uploaded_waveform(
            filename=request.filename,
            content_base64=request.content_base64,
            sample_rate_hz=request.sample_rate_hz,
            column=request.column,
            question=request.question,
            baseline_filename=request.baseline_filename,
            baseline_base64=request.baseline_base64,
            baseline_preset=request.baseline_preset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_upload", "message": str(exc)}) from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail={"code": "storage_failed", "message": "分析记录保存失败"}) from exc
    if result["run_status"] == "failed":
        status = 503 if result["error_code"] in ("index_unavailable", "missing_api_key") else 502
        message = "请在本地 .env 配置 DEEPSEEK_API_KEY" if result["error_code"] == "missing_api_key" else "上传分析暂时不可用"
        raise HTTPException(status_code=status, detail={"code": result["error_code"], "message": message, "analysis_id": result["analysis_id"]})
    return result


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: str):
    result = read_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "analysis_not_found", "message": analysis_id})
    return result


@app.post("/api/analyses/{analysis_id}/review", status_code=201)
def review_analysis(analysis_id: str, request: ReviewRequest):
    if request.decision not in ("confirmed", "rejected"):
        raise HTTPException(status_code=400, detail={"code": "invalid_decision", "message": request.decision})
    note = (request.note or "").strip()
    if not note:
        raise HTTPException(status_code=400, detail={"code": "invalid_review_note", "message": "请写明复核理由"})
    result = read_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "analysis_not_found", "message": analysis_id})
    if result["run_status"] != "completed":
        raise HTTPException(status_code=409, detail={"code": "analysis_not_completed", "message": analysis_id})
    try:
        return save_review(analysis_id, request.decision, note, datetime.now(timezone.utc).isoformat())
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "already_reviewed", "message": analysis_id}) from exc

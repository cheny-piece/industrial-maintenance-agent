"""FastAPI entry point for sample inspection."""

from fastapi import FastAPI, HTTPException

from app.data import SAMPLES, get_spec, sample_view
from app.retrieval import search_vibration


app = FastAPI(title="Industrial Maintenance Agent", version="0.1.0")


def data_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail={"code": "data_unavailable", "message": str(exc)})


@app.get("/api/samples")
def list_samples() -> list[dict]:
    try:
        return [sample_view(spec) for spec in SAMPLES]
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


@app.get("/api/evidence/vibration")
def read_vibration_evidence() -> list[dict]:
    try:
        return search_vibration()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail={"code": "index_unavailable", "message": str(exc)}) from exc

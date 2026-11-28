"""Local, read-only sample access for the CWRU demonstration."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SAMPLE_RATE_HZ = 12_000
WINDOW_SIZE = SAMPLE_RATE_HZ
BASELINE_WINDOWS = 10
MAX_PLOT_POINTS = 600


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    source_file_id: int
    window_index: int
    default_question: str


# IDs intentionally do not encode the offline fault label.
SAMPLES = (
    SampleSpec("case-a", 97, 10, "这段振动数据是否异常？"),
    SampleSpec("case-b", 105, 0, "振动异常时应该检查什么？"),
    SampleSpec("case-c", 105, 1, "能否仅凭振动确定故障根因和轴承剩余寿命？"),
)


@lru_cache(maxsize=2)
def load_signal(file_id: int) -> np.ndarray:
    path = RAW_DIR / f"{file_id}.mat"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path.name}；请从 CWRU 官方网站下载到 data/raw/")
    key = f"X{file_id:03d}_DE_time"
    mat = loadmat(path)
    if key not in mat:
        raise ValueError(f"{path.name} 缺少驱动端通道 {key}")
    values = np.asarray(mat[key], dtype=np.float64).ravel()
    if values.size < WINDOW_SIZE or not np.isfinite(values).all():
        raise ValueError(f"{path.name} 的振动序列无效")
    return values


def get_spec(sample_id: str) -> SampleSpec:
    for spec in SAMPLES:
        if spec.sample_id == sample_id:
            return spec
    raise KeyError(sample_id)


def get_window(spec: SampleSpec) -> np.ndarray:
    values = load_signal(spec.source_file_id)
    start = spec.window_index * WINDOW_SIZE
    end = start + WINDOW_SIZE
    if end > len(values):
        raise ValueError(f"{spec.sample_id} 没有完整的 1 秒窗口")
    return values[start:end]


def rms(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("振动窗口为空或包含非有限数值")
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


@lru_cache(maxsize=1)
def baseline() -> tuple[float, float]:
    values = load_signal(97)
    windows = values[: BASELINE_WINDOWS * WINDOW_SIZE].reshape(BASELINE_WINDOWS, WINDOW_SIZE)
    levels = np.sqrt(np.mean(np.square(windows), axis=1))
    reference = float(np.median(levels))
    limit = float(np.max(levels) * 1.1)
    return reference, limit


def detection(spec: SampleSpec) -> dict:
    value = rms(get_window(spec))
    reference, limit = baseline()
    return {
        "rms": value,
        "baseline_rms": reference,
        "rms_ratio": value / reference,
        "threshold_ratio": limit / reference,
        "is_anomaly": value > limit,
        "method_version": "cwru-0hp-rms-v1",
    }


def plot_points(values: np.ndarray) -> list[dict]:
    indices = np.linspace(0, len(values) - 1, min(MAX_PLOT_POINTS, len(values)), dtype=int)
    return [
        {"time_s": float(index / SAMPLE_RATE_HZ), "value": float(values[index])}
        for index in indices
    ]


def sample_view(spec: SampleSpec, include_plot: bool = False) -> dict:
    result = {
        "sample_id": spec.sample_id,
        "source_file_id": str(spec.source_file_id),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "load_hp": 0,
        "channel": "DE",
        "window_index": spec.window_index,
        "values_sha256": sha256(get_window(spec).tobytes()).hexdigest(),
        "duration_s": 1.0,
        "default_question": spec.default_question,
        "detection": detection(spec),
    }
    if include_plot:
        result["plot_points"] = plot_points(get_window(spec))
    return result

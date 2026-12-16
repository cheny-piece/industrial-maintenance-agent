"""Local, read-only waveform samples from CWRU and VIT test benches."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert
from openpyxl import load_workbook

from app.source_manifest import TAPER_MD5, TAPER_SOURCE_URL, verify_taper_file


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SAMPLE_RATE_HZ = 12_000
WINDOW_SIZE = SAMPLE_RATE_HZ
BASELINE_WINDOWS = 10
MAX_PLOT_POINTS = 600
TAPER_RATE_HZ = 12_800
TAPER_WINDOW_SIZE = TAPER_RATE_HZ


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    source_file_id: int
    window_index: int
    default_question: str


@dataclass(frozen=True)
class TaperSpec:
    sample_id: str
    source_file_id: str
    window_index: int
    default_question: str


# IDs intentionally do not encode the offline fault label.
SAMPLES = (
    SampleSpec("case-a", 97, 10, "这段振动数据是否异常？"),
    SampleSpec("case-b", 105, 0, "振动异常时应该检查什么？"),
    SampleSpec("case-c", 105, 1, "能否仅凭振动确定故障根因和轴承剩余寿命？"),
    TaperSpec("case-d", "H_Trail_2_at_1100_rpm.xlsx", 0, "这段振动数据是否异常？"),
    TaperSpec("case-e", "F1_trail2_1100_rpm.xlsx", 0, "振动升高时应该检查什么？"),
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


def load_taper_signal(filename: str) -> np.ndarray:
    path = RAW_DIR / "vit-taper" / filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {filename}；请运行 python -m scripts.validate_taper_data --download")
    verify_taper_file(path)
    return _parse_taper_signal(path)


@lru_cache(maxsize=8)
def _parse_taper_signal(path: Path) -> np.ndarray:
    filename = path.name
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        headers = next(rows)
        units = next(rows)
        if "x" not in headers or units[headers.index("x")] != "g":
            raise ValueError(f"{filename} 缺少单位为 g 的 x 轴振动列")
        index = headers.index("x")
        values = np.fromiter((float(row[index]) for row in rows), dtype=np.float64)
    finally:
        book.close()
    if len(values) < TAPER_WINDOW_SIZE or not np.isfinite(values).all():
        raise ValueError(f"{filename} 的振动序列无效")
    return values


def load_taper_window(filename: str, window_index: int) -> np.ndarray:
    path = RAW_DIR / "vit-taper" / filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {filename}；请运行 python -m scripts.validate_taper_data --download")
    verify_taper_file(path)
    return _parse_taper_window(path, window_index)


@lru_cache(maxsize=4)
def _parse_taper_window(path: Path, window_index: int) -> np.ndarray:
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        headers = next(rows)
        units = next(rows)
        if "x" not in headers or units[headers.index("x")] != "g":
            raise ValueError(f"{path.name} 缺少单位为 g 的 x 轴振动列")
        column = headers.index("x")
        start = window_index * TAPER_WINDOW_SIZE
        selected = islice(rows, start, start + TAPER_WINDOW_SIZE)
        values = np.fromiter((float(row[column]) for row in selected), dtype=np.float64)
    finally:
        book.close()
    if len(values) != TAPER_WINDOW_SIZE or not np.isfinite(values).all():
        raise ValueError(f"{path.name} 没有有效的完整 1 秒窗口 {window_index}")
    return values


def get_spec(sample_id: str) -> SampleSpec | TaperSpec:
    for spec in SAMPLES:
        if spec.sample_id == sample_id:
            return spec
    raise KeyError(sample_id)


def get_window(spec: SampleSpec | TaperSpec) -> np.ndarray:
    is_taper = isinstance(spec, TaperSpec)
    if is_taper:
        return load_taper_window(spec.source_file_id, spec.window_index)
    values = load_signal(spec.source_file_id)
    window_size = TAPER_WINDOW_SIZE if is_taper else WINDOW_SIZE
    start = spec.window_index * window_size
    end = start + window_size
    if end > len(values):
        raise ValueError(f"{spec.sample_id} 没有完整的 1 秒窗口")
    return values[start:end]


def rms(values: np.ndarray) -> float:
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("振动窗口为空或包含非有限数值")
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def centered_rms(values: np.ndarray) -> float:
    return rms(values - np.mean(values))


def _top_spectrum_peaks(mag: np.ndarray, freqs: np.ndarray, top_n: int) -> list[dict]:
    max_mag = float(np.max(mag))
    if max_mag == 0.0:
        return []
    local_max = np.where((mag[1:-1] >= mag[:-2]) & (mag[1:-1] > mag[2:]))[0] + 1
    candidates = local_max if local_max.size > 0 else np.array([int(np.argmax(mag))])
    top_indices = candidates[np.argsort(mag[candidates])[::-1][:top_n]]
    return [
        {"freq_hz": round(float(freqs[i]), 2), "relative_amplitude": round(float(mag[i] / max_mag), 4)}
        for i in top_indices
    ]


def spectral_summary(values: np.ndarray, sample_rate_hz: int, top_n: int = 3) -> dict:
    """Compute deterministic FFT, Hilbert envelope spectrum, kurtosis, and crest factor."""
    if values.size < 2 or sample_rate_hz <= 0 or not np.isfinite(values).all():
        raise ValueError("振动窗口无效，无法计算频谱")
    centered = values.astype(np.float64) - np.mean(values, dtype=np.float64)
    centered_rms_val = float(np.sqrt(np.mean(centered ** 2)))
    kurtosis_val = float(np.mean(centered ** 4) / (centered_rms_val ** 4)) if centered_rms_val > 0.0 else 0.0
    crest_val = float(np.max(np.abs(centered)) / centered_rms_val) if centered_rms_val > 0.0 else 0.0

    window = np.hanning(centered.size)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate_hz)[1:]
    mag = np.abs(np.fft.rfft(centered * window))[1:]
    energy = mag ** 2
    total_energy = float(np.sum(energy))
    if total_energy == 0.0:
        return {
            "dominant_freq_hz": 0.0,
            "high_freq_energy_ratio": 0.0,
            "kurtosis": 0.0,
            "crest_factor": 0.0,
            "top_peaks": [],
            "envelope_dominant_freq_hz": 0.0,
            "envelope_top_peaks": [],
        }

    top_peaks = _top_spectrum_peaks(mag, freqs, top_n)
    high_energy = float(np.sum(energy[freqs >= 1000.0]))
    env = np.abs(hilbert(centered))
    env_centered = env - np.mean(env)
    env_mag = np.abs(np.fft.rfft(env_centered * window))[1:]
    env_peaks = _top_spectrum_peaks(env_mag, freqs, top_n)

    return {
        "dominant_freq_hz": top_peaks[0]["freq_hz"] if top_peaks else 0.0,
        "high_freq_energy_ratio": round(high_energy / total_energy, 4),
        "kurtosis": round(kurtosis_val, 4),
        "crest_factor": round(crest_val, 4),
        "top_peaks": top_peaks,
        "envelope_dominant_freq_hz": env_peaks[0]["freq_hz"] if env_peaks else 0.0,
        "envelope_top_peaks": env_peaks,
    }


@lru_cache(maxsize=1)
def baseline() -> tuple[float, float]:
    values = load_signal(97)
    windows = values[: BASELINE_WINDOWS * WINDOW_SIZE].reshape(BASELINE_WINDOWS, WINDOW_SIZE)
    levels = np.sqrt(np.mean(np.square(windows), axis=1))
    reference = float(np.median(levels))
    limit = float(np.max(levels) * 1.1)
    return reference, limit


def taper_baseline() -> tuple[float, float]:
    values = load_taper_signal("H_Trail_1_at_1100_rpm.xlsx")
    windows = values[: len(values) // TAPER_WINDOW_SIZE * TAPER_WINDOW_SIZE].reshape(-1, TAPER_WINDOW_SIZE)
    levels = np.sqrt(np.mean((windows - windows.mean(axis=1, keepdims=True)) ** 2, axis=1))
    return float(np.median(levels)), float(np.max(levels) * 1.1)


def detection(spec: SampleSpec | TaperSpec) -> dict:
    is_taper = isinstance(spec, TaperSpec)
    value = centered_rms(get_window(spec)) if is_taper else rms(get_window(spec))
    reference, limit = taper_baseline() if is_taper else baseline()
    if reference <= 0 or limit <= 0:
        raise ValueError("基线振动为零，无法计算有效阈值")
    return {
        "rms": value,
        "baseline_rms": reference,
        "rms_ratio": value / reference,
        "threshold_ratio": limit / reference,
        "is_anomaly": value > limit,
        "method_version": "vit-1100rpm-x-centered-rms-v1" if is_taper else "cwru-0hp-rms-v1",
        "unit": "g" if is_taper else None,
        "rpm": 1100 if is_taper else None,
        "channel": "x" if is_taper else "DE",
    }


def plot_points(values: np.ndarray, sample_rate_hz: int = SAMPLE_RATE_HZ) -> list[dict]:
    indices = np.linspace(0, len(values) - 1, min(MAX_PLOT_POINTS, len(values)), dtype=int)
    return [
        {"time_s": float(index / sample_rate_hz), "value": float(values[index])}
        for index in indices
    ]


def sample_view(spec: SampleSpec | TaperSpec, include_plot: bool = False) -> dict:
    is_taper = isinstance(spec, TaperSpec)
    sample_rate_hz = TAPER_RATE_HZ if is_taper else SAMPLE_RATE_HZ
    result = {
        "sample_id": spec.sample_id,
        "source_file_id": sha256(spec.source_file_id.encode("utf-8")).hexdigest()[:12] if is_taper else str(spec.source_file_id),
        "sample_rate_hz": sample_rate_hz,
        "load_hp": None if is_taper else 0,
        "rpm": 1100 if is_taper else None,
        "source_name": "VIT taper bearing" if is_taper else "CWRU bearing",
        "source_url": TAPER_SOURCE_URL if is_taper else (
            "https://engineering.case.edu/bearingdatacenter/normal-baseline-data" if spec.source_file_id == 97
            else "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data"
        ),
        "source_md5": TAPER_MD5[spec.source_file_id] if is_taper else None,
        "channel": "x" if is_taper else "DE",
        "window_index": spec.window_index,
        "values_sha256": sha256(get_window(spec).tobytes()).hexdigest(),
        "duration_s": 1.0,
        "default_question": spec.default_question,
        "detection": detection(spec),
        "spectral": spectral_summary(get_window(spec), sample_rate_hz),
    }
    if include_plot:
        result["plot_points"] = plot_points(get_window(spec), sample_rate_hz)
    return result

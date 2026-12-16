"""Validate locally downloaded CWRU samples and the SKF PDF.

Run after downloading 97.mat, 105.mat and skf-troubleshooting.pdf into data/raw/.
Requires numpy, scipy and pypdf.
"""

from pathlib import Path

import numpy as np
from pypdf import PdfReader
from scipy.io import loadmat


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
WINDOW = 12_000


def window_rms(file_id: int) -> np.ndarray:
    data = loadmat(RAW / f"{file_id}.mat")
    values = np.asarray(data[f"X{file_id:03d}_DE_time"]).ravel()
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"Invalid drive-end signal in {file_id}.mat")
    count = len(values) // WINDOW
    if not count:
        raise ValueError(f"No full window in {file_id}.mat")
    rpm = np.asarray(data[f"X{file_id:03d}RPM"]).ravel().tolist()
    print(f"{file_id}.mat: {len(values)} points, {count} full windows, rpm={rpm}")
    return np.sqrt(np.mean(values[: count * WINDOW].reshape(count, WINDOW) ** 2, axis=1))


normal = window_rms(97)
fault = window_rms(105)
baseline = float(np.median(normal[:10]))
limit = float(np.max(normal[:10]) * 1.1)
print(f"baseline_rms={baseline:.8f}, limit_rms={limit:.8f}, threshold_ratio={limit / baseline:.8f}")
print(f"normal_holdout_alerts={int(np.sum(normal[10:] > limit))}/{len(normal[10:])}")
print(f"fault_alerts={int(np.sum(fault > limit))}/{len(fault)}")

reader = PdfReader(RAW / "skf-troubleshooting.pdf")
print(f"skf_pdf_pages={len(reader.pages)}")
for page_number, page in enumerate(reader.pages, 1):
    text = page.extract_text() or ""
    if "Symptom C: Excessive vibration levels" in text:
        print(f"vibration_troubleshooting_pdf_page={page_number}, extracted_chars={len(text)}")

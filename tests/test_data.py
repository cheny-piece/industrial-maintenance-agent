import numpy as np
import pytest

from app.data import MAX_PLOT_POINTS, SAMPLE_RATE_HZ, plot_points, rms, spectral_summary


def test_rms_uses_full_window_and_rejects_invalid_input():
    assert rms(np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5))
    with pytest.raises(ValueError):
        rms(np.array([float("nan")]))


def test_plot_limits_points_and_preserves_time_range():
    points = plot_points(np.arange(SAMPLE_RATE_HZ, dtype=float))
    assert len(points) == MAX_PLOT_POINTS
    assert points[0] == {"time_s": 0.0, "value": 0.0}
    assert points[-1]["value"] == SAMPLE_RATE_HZ - 1
    assert points[-1]["time_s"] == pytest.approx((SAMPLE_RATE_HZ - 1) / SAMPLE_RATE_HZ)


def test_spectral_summary_identifies_dominant_frequency_and_high_freq_ratio():
    t = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    signal = 1.0 * np.sin(2 * np.pi * 120.0 * t) + 2.0 * np.sin(2 * np.pi * 2400.0 * t)
    summary = spectral_summary(signal, SAMPLE_RATE_HZ)
    assert summary["dominant_freq_hz"] == pytest.approx(2400.0, abs=1.0)
    assert summary["high_freq_energy_ratio"] > 0.75
    assert summary["top_peaks"][0]["relative_amplitude"] == pytest.approx(1.0)
    assert any(abs(p["freq_hz"] - 120.0) <= 1.0 for p in summary["top_peaks"])


def test_envelope_and_kurtosis_detect_modulated_impacts():
    t = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    # Periodic 50 Hz impulse-like modulation of a 2500 Hz resonance carrier.
    impulses = np.exp(-((np.mod(t, 1.0 / 50.0) - 0.002) ** 2) / (2 * 0.0005 ** 2))
    signal = impulses * np.sin(2 * np.pi * 2500.0 * t)
    summary = spectral_summary(signal, SAMPLE_RATE_HZ)
    assert summary["kurtosis"] > 3.0
    assert summary["crest_factor"] > 3.0
    assert summary["envelope_dominant_freq_hz"] == pytest.approx(50.0, abs=1.0)

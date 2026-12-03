import numpy as np
import pytest

from app.data import MAX_PLOT_POINTS, SAMPLE_RATE_HZ, plot_points, rms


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

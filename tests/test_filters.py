"""Marker filters: the same response as scipy, and never across a gap."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import make_smoothing_spline
from scipy.signal import butter, filtfilt

from openmotionlabel.filters import (
    FilterRecipe,
    apply_recipe,
    butterworth,
    runs,
    smoothing_spline,
)

RATE = 100.0


def noisy(n: int = 400, seed: int = 0) -> np.ndarray:
    t = np.arange(n) / RATE
    rng = np.random.default_rng(seed)
    clean = np.column_stack([300 * np.sin(2 * np.pi * t), 100 * np.cos(2 * np.pi * 0.5 * t), t])
    return clean + rng.normal(0, 2, clean.shape)


def test_runs() -> None:
    assert runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]
    assert runs(np.zeros(3, dtype=bool)) == []


def test_butterworth_matches_scipy() -> None:
    x = noisy()
    b, a = butter(2, 6.0 / (RATE / 2))
    assert np.allclose(butterworth(x, RATE, 6.0, 2), filtfilt(b, a, x, axis=0))
    b4, a4 = butter(4, 10.0 / (RATE / 2))
    assert np.allclose(butterworth(x[:, 0], RATE, 10.0, 4), filtfilt(b4, a4, x[:, 0]))


def test_butterworth_filters_each_stretch_between_gaps_on_its_own() -> None:
    x = noisy()
    x[100:120] = np.nan
    x[300] = np.nan
    out = butterworth(x, RATE, 6.0, 2)
    b, a = butter(2, 6.0 / (RATE / 2))
    assert np.isnan(out[100:120]).all() and np.isnan(out[300]).all()
    for start, stop in ((0, 100), (120, 300), (301, 400)):
        assert np.allclose(out[start:stop], filtfilt(b, a, x[start:stop], axis=0))
    short = np.array([1.0, 2.0, np.nan, 5.0, 6.0, 7.0, 8.0])
    result = butterworth(short, RATE, 6.0, 2)
    assert result[0] == 1.0 and result[1] == 2.0  # too short: left as it was
    assert np.isfinite(result[3:]).all()


def test_butterworth_response_at_the_cutoff() -> None:
    t = np.arange(4000) / RATE
    gain = {}
    for frequency in (1.0, 6.0, 20.0):
        out = butterworth(np.sin(2 * np.pi * frequency * t), RATE, 6.0, 2)
        middle = slice(1000, 3000)
        gain[frequency] = out[middle].std() / np.sin(2 * np.pi * frequency * t)[middle].std()
    assert gain[1.0] > 0.99
    assert gain[6.0] == pytest.approx(0.5, abs=0.02)  # -6 dB: the two passes square the response
    assert gain[20.0] < 0.1


def test_recipe_checks() -> None:
    FilterRecipe("butterworth", 6.0, 2).check(RATE)
    with pytest.raises(ValueError, match="cutoff"):
        FilterRecipe("butterworth", 50.0, 2).check(RATE)
    with pytest.raises(ValueError, match="order"):
        FilterRecipe("butterworth", 6.0, 0).check(RATE)
    with pytest.raises(ValueError, match="unknown filter"):
        FilterRecipe("median").check(RATE)  # type: ignore[arg-type]
    assert FilterRecipe().describe() == "no filter"
    assert "zero lag" in FilterRecipe("butterworth").describe()


def test_smoothing_spline_matches_scipy_on_each_stretch() -> None:
    x = noisy(200)
    x[80:90] = np.nan
    out = smoothing_spline(x)
    assert np.isnan(out[80:90]).all()
    t = np.arange(90, 200, dtype=float)
    assert np.allclose(out[90:, 1], make_smoothing_spline(t, x[90:, 1])(t))
    assert np.abs(out[:80, 0] - x[:80, 0]).mean() < 2.0


def test_apply_recipe() -> None:
    x = noisy()
    assert np.allclose(apply_recipe(x, RATE, FilterRecipe()), x)
    assert np.allclose(
        apply_recipe(x, RATE, FilterRecipe("butterworth", 8.0, 2)), butterworth(x, RATE, 8.0, 2)
    )
    assert np.allclose(apply_recipe(x, RATE, FilterRecipe("spline")), smoothing_spline(x))

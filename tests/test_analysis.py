"""Checks on the analyses built on top of single runs: seed statistics."""
import numpy as np
import pytest

from kinoform_sim.evaluation.io import load_sweep, save_sweep
from kinoform_sim.evaluation.metrics import FWHM, focal_efficiency
from kinoform_sim.evaluation.runner import GridSpec
from kinoform_sim.evaluation.sweep import sweep_error
from kinoform_sim.optics import LensDesign, random_etch

E, F, R = 8.0e3, 0.1, 1e-4
GRID = GridSpec(Lx=3e-4, Lz=10000, N=40000)
DESIGN = LensDesign("kinoform", f=F, R=R, energy=E)


# ---- seed statistics --------------------------------------------------------

@pytest.fixture(scope="module")
def seeded_sweep():
    return sweep_error(DESIGN, GRID, random_etch, "max_err", [0.0, 2e-7, 4e-7],
                       error_kwargs={"distribution": "gaussian", "seed": 99}, seeds=4,
                       metrics=(focal_efficiency, FWHM), keep_profiles=2, name="Rough", verbose=False)


def test_seeded_sweep_statistics(seeded_sweep):
    s = seeded_sweep.series[0]
    assert seeded_sweep.seeds == [0, 1, 2, 3]
    assert "seed" not in seeded_sweep.error_kwargs          # the swept seeds replace the fixed one
    samples = s.samples["focal_efficiency"]
    assert samples.shape == (4, 3)
    np.testing.assert_allclose(s.values["focal_efficiency"], samples.mean(axis=0))
    np.testing.assert_allclose(s.spread["focal_efficiency"], samples.std(axis=0))
    assert s.spread["focal_efficiency"][0] == pytest.approx(0, abs=1e-12)   # no roughness, no scatter
    assert s.spread["focal_efficiency"][-1] > 0                             # different surfaces differ


def test_one_seed_equals_fixed_seed():
    kwargs = dict(metrics=(focal_efficiency, FWHM), verbose=False)
    fixed = sweep_error(DESIGN, GRID, random_etch, "max_err", [3e-7], error_kwargs={"seed": 7}, **kwargs)
    seeded = sweep_error(DESIGN, GRID, random_etch, "max_err", [3e-7], seeds=[7], **kwargs)
    for metric in ("focal_efficiency", "FWHM"):
        np.testing.assert_array_equal(fixed.series[0].values[metric], seeded.series[0].values[metric])
    assert fixed.series[0].spread is None and fixed.seeds is None


def test_seeded_sweep_roundtrip_and_plots(seeded_sweep, tmp_path):
    from kinoform_sim.plotting.sweeps import plot_sweep_row, plot_sweep_split

    save_sweep(seeded_sweep, tmp_path)
    loaded = load_sweep(tmp_path)
    assert loaded.seeds == seeded_sweep.seeds
    a, b = loaded.series[0], seeded_sweep.series[0]
    for metric in loaded.metrics:
        np.testing.assert_array_equal(a.samples[metric], b.samples[metric])
        np.testing.assert_allclose(a.spread[metric], b.spread[metric])

    plot_sweep_row(loaded, tmp_path / "row.png")
    plot_sweep_split(loaded, tmp_path / "split.png")
    assert (tmp_path / "row.png").stat().st_size > 0 and (tmp_path / "split.png").stat().st_size > 0

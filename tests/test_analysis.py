"""Checks on the analyses built on top of single runs: seed statistics, tolerances, through-focus scans."""
import numpy as np
import pytest

from kinoform_sim.evaluation.comparison import LensCase, make_spectrum
from kinoform_sim.evaluation.io import (load_sweep, load_through_focus, save_sweep, save_through_focus)
from kinoform_sim.evaluation.metrics import FWHM, focal_efficiency
from kinoform_sim.evaluation.runner import GridSpec, focal_window
from kinoform_sim.evaluation.sweep import sweep_error
from kinoform_sim.evaluation.throughfocus import depth_of_focus, through_focus
from kinoform_sim.evaluation.tolerance import crossing, tolerances
from kinoform_sim.optics import LensDesign, kinoform_sidewall_taper, random_etch, zone_shift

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


# ---- tolerances -------------------------------------------------------------

def test_crossing_interpolates():
    x = [0.0, 10.0, 20.0, 30.0]
    assert crossing(x, [1.0, 0.95, 0.85, 0.5], 0.9, rising=False) == (pytest.approx(15.0), "ok")
    assert crossing(x, [1.0, 1.05, 1.15, 2.0], 1.1, rising=True) == (pytest.approx(15.0), "ok")


def test_crossing_follows_sweep_order():
    # a sweep that runs downwards (e.g. height 100 % -> 70 %) is read in the order it was run
    value, status = crossing([1.0, 0.9, 0.8, 0.7], [1.0, 0.95, 0.85, 0.5], 0.9, rising=False)
    assert (value, status) == (pytest.approx(0.85), "ok")


def test_crossing_edge_cases():
    x = [0.0, 10.0, 20.0]
    assert crossing(x, [1.0, 0.99, 0.98], 0.9, rising=False) == (20.0, "beyond")
    assert crossing(x, [0.5, 0.4, 0.3], 0.9, rising=False) == (0.0, "below")
    assert crossing(x, [1.0, 1.02, np.nan], 1.1, rising=True) == (10.0, "undefined")
    # only the first failure counts, even if the metric recovers afterwards
    assert crossing([0, 10, 20, 30], [1.0, 0.8, 0.95, 0.8], 0.9, rising=False) == (pytest.approx(5.0), "ok")


def test_tolerances_of_a_sweep():
    result = sweep_error(DESIGN, GRID, kinoform_sidewall_taper, "err", np.linspace(0, 1e-7, 6),
                         error_kwargs={"proportion": 1.0}, metrics=(focal_efficiency, FWHM), verbose=False)
    rows = {row["metric"]: row for row in tolerances(result, {"focal_efficiency": -0.10, "FWHM": 0.10})}

    eff = rows["focal_efficiency"]
    assert eff["status"] == "ok" and 0 < eff["tolerance"] < 1e-7
    assert eff["threshold"] == pytest.approx(0.9 * eff["reference"])
    # the sweep really is inside tolerance just before that point and outside just after
    values = result.series[0].values["focal_efficiency"]
    j = np.searchsorted(result.err_values, eff["tolerance"])
    assert values[j - 1] >= eff["threshold"] > values[j]
    # a stricter criterion gives a tighter tolerance
    strict = tolerances(result, {"focal_efficiency": -0.02})[0]
    assert strict["tolerance"] < eff["tolerance"]


# ---- through-focus ----------------------------------------------------------

@pytest.fixture(scope="module")
def scans():
    dof = depth_of_focus(DESIGN)
    z = F + np.linspace(-5 * dof, 5 * dof, 41)
    window = focal_window(DESIGN, GRID, widths=30)
    cases = [LensCase("Ideal", DESIGN), LensCase("Shifted", DESIGN, errors=[(zone_shift, {"err": 2e-8})])]
    return [through_focus(case, GRID, z, window, verbose=False) for case in cases]


def test_ideal_lens_focuses_at_f(scans):
    ideal = scans[0]
    dof = depth_of_focus(DESIGN)
    assert abs(ideal.focal_shift) < 0.05 * dof
    assert ideal.best["I_max"] == pytest.approx(ideal.nominal["I_max"], rel=1e-3)
    assert dof < ideal.depth_of_focus < 6 * dof          # the axial FWHM is a few nominal depths of focus
    assert ideal.intensity.shape == (41, len(ideal.x)) and len(ideal.x) <= 1024
    # the peak-intensity curve is highest at the centre of the scan
    assert np.argmax(ideal.curves["I_max"]) == 20


def test_zone_shift_moves_the_focus_and_refocusing_recovers_it(scans):
    ideal, shifted = scans
    assert shifted.focal_shift > 0.2 * depth_of_focus(DESIGN)
    assert shifted.nominal["I_max"] < 0.97 * ideal.nominal["I_max"]      # looks degraded at z = f ...
    assert shifted.best["I_max"] > 0.99 * ideal.best["I_max"]            # ... but is nearly ideal at best focus


def test_polychromatic_scan_runs_and_is_dimmer():
    dof = depth_of_focus(DESIGN)
    grid = GRID.replace(precision="single")
    window = focal_window(DESIGN, grid, widths=30)
    energies, weights = make_spectrum(E, 0.3, 9)
    z = F + np.linspace(-4 * dof, 4 * dof, 9)
    mono = through_focus(LensCase("Mono", DESIGN), grid, z, window, verbose=False)
    poly = through_focus(LensCase("Poly", DESIGN), grid, z, window, energies=energies, weights=weights, verbose=False)
    assert poly.best["I_max"] < 0.8 * mono.best["I_max"]


def test_through_focus_roundtrip_and_plot(scans, tmp_path):
    from kinoform_sim.plotting.throughfocus import plot_through_focus

    save_through_focus(scans, tmp_path)
    loaded = load_through_focus(tmp_path)
    assert [s.name for s in loaded] == ["Ideal", "Shifted"]
    for a, b in zip(loaded, scans):
        np.testing.assert_array_equal(a.z, b.z)
        np.testing.assert_array_equal(a.intensity, b.intensity)
        assert set(a.curves) == set(b.curves)
        np.testing.assert_array_equal(a.curves["I_max"], b.curves["I_max"])
        assert a.focal_shift == pytest.approx(b.focal_shift)
        assert a.best == pytest.approx(b.best)

    plot_through_focus(loaded, tmp_path / "tf.png")
    assert (tmp_path / "tf.png").stat().st_size > 0

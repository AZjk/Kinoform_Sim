"""Checks on the thick-lens (multislice) model and its comparison with the thin-lens model."""
import numpy as np
import pytest
import scipy.constants as const

from kinoform_sim.evaluation.comparison import LensCase, make_spectrum
from kinoform_sim.evaluation.metrics import FWHM, focal_efficiency, total_power
from kinoform_sim.evaluation.runner import GridSpec, collect_metrics, focus, illuminate, make_beam
from kinoform_sim.evaluation.sweep import sweep_error
from kinoform_sim.evaluation.thicklens import compare_models, slice_convergence, summary_rows
from kinoform_sim.optics import (AngularSpectrum, LensDesign, angular_spectrum_method, kinoform_height_shrink,
                                 lens_thickness, multislice)

E = 8.0e3
GRID = GridSpec(Lx=3e-4, Lz=10000, N=40000)
HIGH_RES = LensDesign("kinoform", f=0.1, R=1e-4, energy=E)
LOW_RES = LensDesign("kinoform", f=1.0, R=5e-5, energy=E)


def _efficiency(design, slice_thickness=None, flat_side="upstream"):
    simulation = GRID.build()
    lens = design.build(simulation)
    wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, slice_thickness=slice_thickness,
                       flat_side=flat_side)
    return collect_metrics(P_in, wave, lens, "lens")["eff"]


def test_uniform_slab_is_a_phase_and_a_vacuum_step():
    """A slab of constant thickness commutes with diffraction, so the result is known exactly."""
    simulation = GRID.build()
    lens = HIGH_RES.build(simulation)
    T = 5e-6
    lens.aperture_field = np.ones_like(lens.aperture_field)
    lens.profile = np.full(simulation.Nx, T)

    wave = make_beam(simulation, E, w0=2e-5)
    start = wave.field.copy()
    assert multislice(lens, wave, slice_thickness=5e-7) == pytest.approx(T)
    assert wave.z == pytest.approx(T)

    k = 2 * const.pi / wave.wavelength
    expected = angular_spectrum_method(start, wave.wavelength, simulation, T)
    expected = expected * np.exp(1j * k * (lens.n - 1) * T) * np.exp(-1j * k * T)   # no carrier in multislice
    np.testing.assert_allclose(wave.field, expected, atol=1e-9 * np.abs(expected).max())


def test_lossless_lens_conserves_power():
    simulation = GRID.build()
    lens = HIGH_RES.build(simulation)
    lens.n = complex(lens.n.real, 0.0)
    wave = make_beam(simulation, E)
    wave.filter(lens)
    before = np.sum(np.abs(wave.field)**2)
    multislice(lens, wave, slice_thickness=5e-7)
    # every step is a pure phase in real or in Fourier space
    assert np.sum(np.abs(wave.field)**2) == pytest.approx(before, rel=1e-10)
    assert total_power(wave) == pytest.approx(before * simulation.dx, rel=1e-4)


def test_wide_zones_reproduce_the_thin_lens():
    # 3 um zones in a 20 um thick lens: the wave does not spread inside the lens
    thin, thick = _efficiency(LOW_RES), _efficiency(LOW_RES, slice_thickness=5e-7)
    assert thick == pytest.approx(thin, rel=0.01)


def test_narrow_zones_lose_efficiency_in_the_thick_model():
    # 155 nm zones in a 20 um thick lens: the thin-lens model is too optimistic
    thin, thick = _efficiency(HIGH_RES), _efficiency(HIGH_RES, slice_thickness=5e-7)
    assert 0.80 < thick / thin < 0.95
    # which side faces the beam matters only a little
    assert _efficiency(HIGH_RES, slice_thickness=5e-7, flat_side="downstream") == pytest.approx(thick, rel=0.03)


def test_result_converges_with_slice_thickness():
    rows = slice_convergence(LensCase("Kinoform", HIGH_RES), GRID, [2e-6, 5e-7, 2e-7])
    assert [row["slices"] for row in rows] == [11, 41, 102]
    eff = [row["eff"] for row in rows]
    assert eff[1] == pytest.approx(eff[2], rel=2e-3) and eff[0] == pytest.approx(eff[2], rel=5e-3)


def test_thin_structures_agree_better():
    """Cutting the zone height cuts the thickness, and the two models come together."""
    def ratio(height):
        errors = [(kinoform_height_shrink, {"height": height, "proportion": True})]
        simulation = GRID.build()
        results = []
        for dz in (None, 5e-7):
            simulation = GRID.build()
            lens = HIGH_RES.build(simulation, errors=errors)
            wave, P_in = focus(lens, AngularSpectrum(simulation), E, slice_thickness=dz)
            results.append(collect_metrics(P_in, wave, lens, "lens")["eff"])
        return results[1] / results[0]

    assert abs(1 - ratio(0.2)) < abs(1 - ratio(1.0))


def test_models_compared_through_focus():
    comparison = compare_models(LensCase("Kinoform", HIGH_RES), GRID, slice_thickness=5e-7, num=9, verbose=False)
    assert comparison.thickness == pytest.approx(HIGH_RES.wavelength / (1 - HIGH_RES.refractive_index().real),
                                                 rel=0.01)
    row = summary_rows([comparison])[0]
    assert 0.80 < row["eff_ratio_best"] < 0.95                 # the loss is not a focal shift
    assert row["fwhm_best_thick"] > row["fwhm_best_thin"]
    assert abs(comparison.thick.focal_shift) < 3e-5


def test_sweep_with_the_thick_model():
    kwargs = dict(designs=HIGH_RES, grid=GRID, error_model=kinoform_height_shrink, param="height",
                  err_values=[1.0, 0.5], error_kwargs={"proportion": True},
                  metrics=(focal_efficiency, FWHM), verbose=False)
    thin, thick = sweep_error(**kwargs).series[0], sweep_error(**kwargs, slice_thickness=5e-7).series[0]
    assert thick.reference["focal_efficiency"] < thin.reference["focal_efficiency"]
    assert np.all(thick.values["focal_efficiency"] < thin.values["focal_efficiency"])
    assert thick.values["focal_efficiency"][1] < thick.values["focal_efficiency"][0]


def test_multislice_rejects_what_it_cannot_do():
    simulation = GRID.build()
    lens = HIGH_RES.build(simulation)
    with pytest.raises(ValueError):
        multislice(lens, make_beam(simulation, E), flat_side="sideways")
    energies, weights = make_spectrum(E, 0.1, 3)
    with pytest.raises(NotImplementedError):
        illuminate(lens, E, energies=energies, weights=weights, slice_thickness=5e-7)


def test_lens_thickness_is_the_two_pi_height():
    lens = HIGH_RES.build(GRID.build())
    assert lens_thickness(lens) == pytest.approx(lens.height, rel=0.01)

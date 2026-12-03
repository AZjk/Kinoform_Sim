"""Checks on tilted lenses and divergent beams."""
import numpy as np
import pytest

from kinoform_sim.evaluation.alignment import tilt_sweep, tilt_tolerances
from kinoform_sim.evaluation.comparison import LensCase
from kinoform_sim.evaluation.divergence import (angular_samples, angular_spread_sweep, source_distance_scan,
                                                spread_tolerances)
from kinoform_sim.evaluation.runner import GridSpec, collect_metrics, focus, image_distance, make_beam
from kinoform_sim.optics import AngularSpectrum, LensDesign, lens_thickness, multislice, projected_thickness

E = 8.0e3
GRID = GridSpec(Lx=3e-4, Lz=10000, N=40000)
HIGH_RES = LensDesign("kinoform", f=0.1, R=1e-4, energy=E)
LOW_RES = LensDesign("kinoform", f=1.0, R=5e-5, energy=E)


def _focus(design, **kwargs):
    simulation = GRID.build()
    lens = design.build(simulation)
    wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, **kwargs)
    metrics = collect_metrics(P_in, wave, lens, "lens", design.wavelength)
    return metrics, np.asarray(wave.grid, dtype=float), np.asarray(wave.intensity(), dtype=float)


# --------------------------------------------------------------------------------- tilt

def test_projection_without_tilt_is_the_profile():
    lens = HIGH_RES.build(GRID.build())
    np.testing.assert_allclose(projected_thickness(lens, 0.0), np.asarray(lens.profile, dtype=float),
                               atol=1e-12 * lens_thickness(lens))


def test_tilt_moves_material_sideways_without_changing_its_amount():
    lens = HIGH_RES.build(GRID.build())
    profile = np.asarray(lens.profile, dtype=float)
    tilted = projected_thickness(lens, 3e-3)
    assert tilted.sum() == pytest.approx(profile.sum(), rel=1e-9)
    assert np.abs(tilted - profile).max() > 0.1 * lens_thickness(lens)    # the walls are smeared


def test_pivot_only_translates_the_lens():
    lens = LOW_RES.build(GRID.build())
    x = np.asarray(lens.grid, dtype=float)
    tilt, T = 2e-2, lens_thickness(lens)
    middle = projected_thickness(lens, tilt, pivot=0.5)
    front = projected_thickness(lens, tilt, pivot=0.0)
    # rotating about the front face instead of the middle displaces the lens by T/2 tan(tilt)
    shifted = np.interp(x - 0.5 * T * np.tan(tilt), x, middle, left=0.0, right=0.0)
    assert np.abs(front - shifted).max() < 0.02 * T


def test_tilt_sign_does_not_matter_for_a_symmetric_lens():
    plus, _, _ = _focus(HIGH_RES, tilt=3e-3)
    minus, _, _ = _focus(HIGH_RES, tilt=-3e-3)
    assert plus["eff"] == pytest.approx(minus["eff"], rel=1e-3)


def test_tilt_lowers_the_efficiency_of_fine_zones_in_both_models():
    flat, _, _ = _focus(HIGH_RES)
    projected, _, _ = _focus(HIGH_RES, tilt=5e-3)
    thick, _, _ = _focus(HIGH_RES, tilt=5e-3, slice_thickness=2e-7)
    assert projected["eff"] < 0.7 * flat["eff"]
    assert thick["eff"] < 0.7 * flat["eff"]
    # the focus stays on the axis of the beam
    _, x, intensity = _focus(HIGH_RES, tilt=5e-3, slice_thickness=2e-7)
    assert abs(x[np.argmax(intensity)]) < 2e-8


def test_tilt_acts_like_a_sidewall_taper_of_thickness_times_angle():
    """The same small tilt costs the coarse lens far less than the fine one."""
    tilt = 3e-3
    fine = _focus(HIGH_RES, tilt=tilt)[0]["eff"] / _focus(HIGH_RES)[0]["eff"]
    coarse = _focus(LOW_RES, tilt=tilt)[0]["eff"] / _focus(LOW_RES)[0]["eff"]
    assert fine < 0.75
    assert coarse > 0.98


def test_projection_matches_multislice_for_wide_zones():
    projected, _, _ = _focus(LOW_RES, tilt=3e-2)
    thick, _, _ = _focus(LOW_RES, tilt=3e-2, slice_thickness=2e-7)
    assert thick["eff"] == pytest.approx(projected["eff"], rel=0.01)


def test_multislice_rejects_a_tilt_in_two_dimensions():
    grid = GridSpec(Lx=1e-4, Lz=10, N=64, dim=2)
    simulation = grid.build()
    lens = LensDesign("kinoform", f=1.0, R=4e-5, energy=E).build(simulation)
    wave = make_beam(simulation, E)
    with pytest.raises(NotImplementedError):
        multislice(lens, wave, slice_thickness=5e-6, tilt=1e-3)


def test_tilt_sweep_and_tolerances():
    grid = GRID.replace(N=20000)
    case = LensCase(name="Kinoform", design=HIGH_RES)
    sweep = tilt_sweep(case, grid, [0.0, 2e-3, 4e-3], slice_thickness=5e-7, num=5, verbose=False)
    assert set(sweep.models) == {"projected", "multislice", "multislice_reversed"}
    for data in sweep.models.values():
        assert np.all(np.diff(data["best"]["eff"]) < 0)
    rows = {row["model"]: row for row in tilt_tolerances(sweep)}
    assert rows["projected"]["efficiency_status"] == "ok"
    assert 0 < rows["projected"]["efficiency_tolerance"] < 4e-3


# --------------------------------------------------------------------------- divergence

def test_image_distance():
    assert image_distance(0.1) == pytest.approx(0.1)
    assert image_distance(0.1, np.inf) == pytest.approx(0.1)
    assert image_distance(0.1, 10.0) == pytest.approx(0.1 * 10 / 9.9)
    with pytest.raises(ValueError):
        image_distance(1.0, 0.5)


def test_point_source_is_imaged_to_the_conjugate_plane():
    plane, _, _ = _focus(HIGH_RES)
    p = 10.0
    q = image_distance(HIGH_RES.f, p)
    at_f, _, _ = _focus(HIGH_RES, source_distance=p)
    at_q, _, _ = _focus(HIGH_RES, source_distance=p, distance=q)
    assert at_f["I_max"] < 0.2 * plane["I_max"]                 # 1 mm out of focus
    # in focus again, with a spot larger by q/f and nothing lost
    assert at_q["fwhm"] == pytest.approx(plane["fwhm"] * q / HIGH_RES.f, rel=0.01)
    assert at_q["I_max"] * q / HIGH_RES.f == pytest.approx(plane["I_max"], rel=0.01)


def test_inclined_beam_moves_the_focus_by_f_times_angle():
    angle = 2e-6
    reference, x, on_axis = _focus(HIGH_RES)
    inclined, _, intensity = _focus(HIGH_RES, angles=[angle])
    assert x[np.argmax(intensity)] == pytest.approx(HIGH_RES.f * angle, abs=GRID.Lx / GRID.N)
    assert inclined["I_max"] == pytest.approx(reference["I_max"], rel=1e-2)    # the peak falls between samples
    assert inclined["P_in"] == pytest.approx(reference["P_in"], rel=1e-6)


def test_angular_spread_blurs_the_focus_with_the_image_of_the_source():
    sigma = 3e-7
    reference, x, on_axis = _focus(HIGH_RES)
    angles, weights = angular_samples(sigma, HIGH_RES.wavelength, 2 * HIGH_RES.R)
    spread, _, intensity = _focus(HIGH_RES, angles=angles, angle_weights=weights)

    # every angle gives the same spot, displaced by f * angle: a convolution
    dx = x[1] - x[0]
    kernel_x = np.arange(-400, 401) * dx
    kernel = np.exp(-kernel_x**2 / (2 * (HIGH_RES.f * sigma)**2))
    kernel[np.abs(kernel_x) > 3 * HIGH_RES.f * sigma] = 0.0      # the samples stop at 3 sigma
    expected = np.convolve(on_axis, kernel / kernel.sum(), mode="same")
    centre = np.abs(x) < 3e-7
    assert np.abs(intensity - expected)[centre].max() < 0.02 * expected.max()

    assert spread["P_in"] == pytest.approx(reference["P_in"], rel=1e-6)   # weights are normalised
    assert spread["fwhm"] > 1.3 * reference["fwhm"]
    assert spread["I_max"] < 0.8 * reference["I_max"]


def test_angles_and_energies_cannot_be_combined():
    with pytest.raises(ValueError):
        make_beam(GRID.build(), E, energies=[E, 1.001 * E], weights=[1, 1], angles=[0.0, 1e-6])


def test_angular_samples():
    angles, weights = angular_samples(0.0, 1.55e-10, 2e-4)
    assert angles.tolist() == [0.0] and weights.tolist() == [1.0]

    sigma = 1e-6
    angles, weights = angular_samples(sigma, 1.55e-10, 2e-4)
    assert len(angles) % 2 == 1
    np.testing.assert_allclose(angles, -angles[::-1], atol=1e-20)
    assert angles[-1] == pytest.approx(3 * sigma)
    assert np.diff(angles).max() <= 1.55e-10 / 2e-4 / 5 * (1 + 1e-9)
    assert weights[len(weights) // 2] == pytest.approx(1.0)


def test_angular_spread_sweep_follows_the_aperture():
    grid = GRID.replace(N=20000)
    unit = HIGH_RES.wavelength / (2 * HIGH_RES.R)                # lambda / D
    result = angular_spread_sweep(LensCase(name="Kinoform", design=HIGH_RES), grid,
                                  np.array([0.0, 0.1, 0.2, 0.3, 0.5, 1.0]) * unit, verbose=False)
    assert np.all(np.diff(result["fwhm"]) > 0)
    tolerance = spread_tolerances(result)
    # a 10 % wider focus needs a source that subtends about a fifth of lambda / D
    assert tolerance["fwhm_status"] == "ok"
    assert tolerance["fwhm_tolerance"] == pytest.approx(0.19 * unit, rel=0.15)
    # far beyond the diffraction limit the spot is the image of the source
    assert result["fwhm"][-1] == pytest.approx(result["fwhm_quadrature"][-1], rel=0.1)


def test_source_distance_scan_finds_the_image_plane():
    grid = GRID.replace(N=20000)
    rows = source_distance_scan(LensCase(name="Kinoform", design=HIGH_RES), grid, [None, 10.0], num=21,
                                verbose=False)
    plane, finite = rows
    assert np.isinf(plane["source_distance"]) and finite["source_distance"] == 10.0
    assert finite["expected_shift"] == pytest.approx(HIGH_RES.f**2 / (10.0 - HIGH_RES.f))
    assert finite["focal_shift"] - plane["focal_shift"] == pytest.approx(finite["expected_shift"], rel=0.02)
    assert finite["I_max_scaled"] == pytest.approx(plane["I_max_scaled"], rel=0.02)
    assert finite["eff_at_f"] < 0.5 * plane["eff_at_f"]


def test_full_width_of_a_lopsided_focus_does_not_depend_on_the_tilt_direction():
    """Coma makes the two half widths differ; only their sum is the same for +tilt and -tilt."""
    from kinoform_sim.evaluation.metrics import FWHM, full_width_half_maximum

    design = LensDesign("parabolic", f=1.0, R=5e-5, energy=E)
    widths = {}
    for tilt in (1e-2, -1e-2):
        simulation = GRID.build()
        lens = design.build(simulation)
        wave, _ = focus(lens, AngularSpectrum(simulation), E, tilt=tilt, pivot=0.0, depth_step=2e-6)
        widths[tilt] = (FWHM(wave), full_width_half_maximum(wave))
    one_sided = [w[0] for w in widths.values()]
    both_sides = [w[1] for w in widths.values()]
    assert abs(one_sided[0] - one_sided[1]) > 0.1 * both_sides[0]
    assert both_sides[0] == pytest.approx(both_sides[1], rel=0.01)
    # for a symmetric focus the two measures agree
    simulation = GRID.build()
    lens = HIGH_RES.build(simulation)
    wave, _ = focus(lens, AngularSpectrum(simulation), E)
    assert full_width_half_maximum(wave) == pytest.approx(FWHM(wave), rel=1e-3)

"""The CuPy (CUDA) backend must reproduce the NumPy one. Skipped where no GPU is available."""
import numpy as np
import pytest

from kinoform_sim import backend
from kinoform_sim.config import load_study
from kinoform_sim.evaluation.comparison import LensCase, make_spectrum
from kinoform_sim.evaluation.runner import GridSpec, collect_metrics, focal_window, focus, make_beam
from kinoform_sim.evaluation.throughfocus import through_focus
from kinoform_sim.optics import (AngularSpectrum, LensDesign, angular_spectrum_method, multislice,
                                 projected_thickness, scaled_angular_spectrum_method)

needs_gpu = pytest.mark.skipif(not backend.gpu_available(), reason="needs CuPy and a CUDA device")

E = 8.0e3
GRID = GridSpec(Lx=3e-4, Lz=10000, N=40000)
GRID_2D = GridSpec(Lx=1.2e-4, Lz=10000, N=256, dim=2)
HIGH_RES = LensDesign("kinoform", f=0.1, R=1e-4, energy=E)
LOW_RES = LensDesign("kinoform", f=1.0, R=5e-5, energy=E)


@pytest.fixture(autouse=True)
def _restore_backend():
    """Every test starts and ends on the NumPy backend."""
    backend.set_backend("numpy")
    yield
    backend.set_backend("numpy")


def _behind_lens(grid, design):
    """Field just behind a thin lens: a realistic input for the propagators."""
    simulation = grid.build()
    lens = design.build(simulation)
    wave = make_beam(simulation, E)
    lens.init_refractive_index(wave)
    wave.filter(lens)
    lens.transform(wave)
    return simulation, np.asarray(wave.field), wave.wavelength


def _relative(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


# ----------------------------------------------------------------------------- selection

def test_default_backend_is_numpy():
    assert backend.get_backend() == "numpy"
    assert not backend.gpu_enabled()
    assert backend.describe() == "numpy (CPU)"


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        backend.set_backend("opencl")
    assert backend.get_backend() == "numpy"


@needs_gpu
def test_use_backend_restores_the_previous_one():
    with backend.use_backend("cupy"):
        assert backend.gpu_enabled()
        assert "cupy" in backend.describe()
    assert backend.get_backend() == "numpy"
    with pytest.raises(ValueError):
        backend.set_backend("cupy", device=10_000)


@needs_gpu
def test_study_command_line_selects_the_backend(tmp_path):
    (tmp_path / "config.yaml").write_text("grid: {N: 1000}\n")
    load_study(tmp_path, argv=["--backend", "cupy"])
    assert backend.gpu_enabled()
    backend.set_backend("numpy")
    load_study(tmp_path, argv=[])
    assert not backend.gpu_enabled()


# ------------------------------------------------------------------------------- kernels

@needs_gpu
@pytest.mark.parametrize("grid, design", [(GRID, HIGH_RES), (GRID.replace(N=40001), HIGH_RES), (GRID_2D, LOW_RES)],
                         ids=["1d", "1d-odd", "2d"])
def test_angular_spectrum_matches_to_rounding(grid, design):
    simulation, field, wavelength = _behind_lens(grid, design)
    cpu = angular_spectrum_method(field, wavelength, simulation, design.f)
    with backend.use_backend("cupy"):
        gpu = angular_spectrum_method(field, wavelength, simulation, design.f)
    assert isinstance(gpu, np.ndarray) and gpu.dtype == cpu.dtype and gpu.shape == cpu.shape
    assert _relative(gpu, cpu) < 1e-12


@needs_gpu
@pytest.mark.parametrize("grid, design, zoom", [(GRID, HIGH_RES, 0.0023), (GRID.replace(N=40001), HIGH_RES, 0.0023),
                                                (GRID_2D, LOW_RES, 0.2)],
                         ids=["1d", "1d-odd", "2d"])
def test_scaled_angular_spectrum_matches_the_nonuniform_fft(grid, design, zoom):
    """The GPU evaluates the zoomed inverse transform exactly; the CPU to the 1e-8 of its non-uniform FFT."""
    simulation, field, wavelength = _behind_lens(grid, design)
    ratios = dict(Rx=zoom, Ry=zoom if simulation.dim == 2 else 1.0)
    cpu = scaled_angular_spectrum_method(field, wavelength, simulation, design.f, **ratios)
    with backend.use_backend("cupy"):
        gpu = scaled_angular_spectrum_method(field, wavelength, simulation, design.f, **ratios)
    assert isinstance(gpu, np.ndarray) and gpu.dtype == cpu.dtype and gpu.shape == cpu.shape
    assert _relative(gpu, cpu) < 1e-7


@needs_gpu
def test_chirp_z_is_the_zoomed_inverse_transform():
    import cupy as cp

    from kinoform_sim.optics.gpu import chirp_z

    rng = np.random.default_rng(0)
    for N in (64, 65):
        a = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        index = np.arange(N) - N // 2
        for ratio in (1.0, 0.37):
            direct = np.exp(2j * np.pi * ratio * np.outer(index, index) / N) @ a
            np.testing.assert_allclose(cp.asnumpy(chirp_z(cp.asarray(a), ratio)), direct, atol=1e-11)
    # along either axis of a 2-D array
    a = rng.standard_normal((6, 64)) + 1j * rng.standard_normal((6, 64))
    index = np.arange(64) - 32
    direct = a @ np.exp(2j * np.pi * 0.5 * np.outer(index, index) / 64).T
    np.testing.assert_allclose(cp.asnumpy(chirp_z(cp.asarray(a), 0.5, axis=1)), direct, atol=1e-11)
    np.testing.assert_allclose(cp.asnumpy(chirp_z(cp.asarray(a.T), 0.5, axis=0)), direct.T, atol=1e-11)


@needs_gpu
def test_single_precision_grid_is_at_least_as_accurate_on_the_gpu():
    simulation, field, wavelength = _behind_lens(GRID, HIGH_RES)
    reference = scaled_angular_spectrum_method(field, wavelength, simulation, HIGH_RES.f, Rx=0.0023)
    single, field32, _ = _behind_lens(GRID.replace(precision="single"), HIGH_RES)
    cpu = scaled_angular_spectrum_method(field32, wavelength, single, HIGH_RES.f, Rx=0.0023)
    with backend.use_backend("cupy"):
        gpu = scaled_angular_spectrum_method(field32, wavelength, single, HIGH_RES.f, Rx=0.0023)
    assert gpu.dtype == np.complex64
    assert _relative(gpu, reference) < 1e-5
    assert _relative(gpu, reference) <= _relative(cpu, reference)


@needs_gpu
@pytest.mark.parametrize("flat_side", ["upstream", "downstream"])
@pytest.mark.parametrize("tilt", [0.0, 2e-3])
def test_multislice_matches_to_rounding(flat_side, tilt):
    fields = {}
    for name in ("numpy", "cupy"):
        with backend.use_backend(name):
            simulation = GRID.build()
            lens = HIGH_RES.build(simulation)
            wave = make_beam(simulation, E)
            lens.init_refractive_index(wave)
            thickness = multislice(lens, wave, slice_thickness=5e-7, flat_side=flat_side, tilt=tilt, pivot=0.3)
            fields[name] = np.asarray(wave.field)
            assert isinstance(wave.field, np.ndarray)
            assert wave.z == pytest.approx(thickness)
    assert _relative(fields["cupy"], fields["numpy"]) < 1e-11


@needs_gpu
def test_multislice_in_two_dimensions_matches():
    fields = {}
    for name in ("numpy", "cupy"):
        with backend.use_backend(name):
            simulation = GRID_2D.build()
            lens = LOW_RES.build(simulation)
            wave = make_beam(simulation, E)
            lens.init_refractive_index(wave)
            multislice(lens, wave, slice_thickness=2e-6)
            fields[name] = np.asarray(wave.field)
    assert _relative(fields["cupy"], fields["numpy"]) < 1e-11


@needs_gpu
def test_projected_thickness_matches():
    lens = HIGH_RES.build(GRID.build())
    cpu = projected_thickness(lens, 3e-3, slice_thickness=5e-7)
    with backend.use_backend("cupy"):
        gpu = projected_thickness(lens, 3e-3, slice_thickness=5e-7)
    assert isinstance(gpu, np.ndarray)
    np.testing.assert_allclose(gpu, cpu, atol=1e-12 * cpu.max())


# ---------------------------------------------------------------------------- end to end

def _metrics(design, **kwargs):
    simulation = GRID.build()
    lens = design.build(simulation)
    wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, **kwargs)
    assert isinstance(wave.field, np.ndarray)
    return collect_metrics(P_in, wave, lens, "lens", design.wavelength)


@needs_gpu
@pytest.mark.parametrize("kwargs", [{}, {"slice_thickness": 5e-7}, {"tilt": 2e-3},
                                    {"slice_thickness": 5e-7, "tilt": 2e-3}, {"source_distance": 10.0}],
                         ids=["thin", "multislice", "thin-tilted", "multislice-tilted", "point-source"])
def test_focus_gives_the_same_metrics(kwargs):
    cpu = _metrics(HIGH_RES, **kwargs)
    with backend.use_backend("cupy"):
        gpu = _metrics(HIGH_RES, **kwargs)
    for key in ("eff", "I_max", "fwhm", "P_in"):
        assert gpu[key] == pytest.approx(cpu[key], rel=1e-9)


@needs_gpu
def test_polychromatic_and_angular_beams_run_on_the_gpu():
    energies, weights = make_spectrum(E, 0.1, 5)
    angles = np.linspace(-3e-7, 3e-7, 5)
    for kwargs in ({"energies": energies, "weights": weights}, {"angles": angles}):
        cpu = _metrics(HIGH_RES, **kwargs)
        with backend.use_backend("cupy"):
            gpu = _metrics(HIGH_RES, **kwargs)
        for key in ("eff", "I_max", "fwhm"):
            assert gpu[key] == pytest.approx(cpu[key], rel=1e-9)


@needs_gpu
def test_through_focus_scan_gives_the_same_curves():
    case = LensCase(name="Kinoform", design=HIGH_RES)
    window = focal_window(HIGH_RES, GRID, widths=30)
    z = HIGH_RES.f + np.linspace(-1e-4, 1e-4, 7)
    cpu = through_focus(case, GRID, z, window, verbose=False, slice_thickness=5e-7)
    with backend.use_backend("cupy"):
        gpu = through_focus(case, GRID, z, window, verbose=False, slice_thickness=5e-7)
    for key in cpu.curves:
        np.testing.assert_allclose(gpu.curves[key], cpu.curves[key], rtol=1e-6)
    assert gpu.best["eff"] == pytest.approx(cpu.best["eff"], rel=1e-6)
    assert gpu.focal_shift == pytest.approx(cpu.focal_shift, abs=1e-9)

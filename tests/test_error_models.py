"""Pass/fail checks on every fabrication error model.

`test_error.py` draws the perturbed profiles for inspection; these checks only make
sure each model runs, returns a usable profile, and actually changes the lens.
"""
import numpy as np
import pytest

from kinoform_sim.evaluation.runner import GridSpec
from kinoform_sim.optics import ERROR_MODELS, LensDesign, LensErrors, get_error

GRID = GridSpec(Lx=3e-4, Lz=10000, N=60000)
E = 8.0e3

# model -> (lens type, keyword arguments of a clearly non-zero error)
CASES = {
    "cap_height": ("kinoform", dict(h=0.9, proportion=True)),
    "cap_floor": ("kinoform", dict(h=0.05, proportion=True)),
    "periodic_etch": ("kinoform", dict(err=-5e-8, interval=3)),
    "random_etch": ("kinoform", dict(max_err=5e-8, distribution="gaussian", seed=42)),
    "gaussian_etch": ("kinoform", dict(max_err=5e-8, seed=67)),
    "zone_shift": ("kinoform", dict(err=1e-8)),
    "zone_removal": ("kinoform", dict(err=1e-7, m=0, direction="in", extend=True, remove_last=False, mutable=True)),
    "zone_quantization": ("kinoform", lambda lens: _staircase(lens)),
    "FZP_sidewall_taper": ("fzp", dict(err=2e-8)),
    "kinoform_sidewall_taper": ("kinoform", dict(err=2e-8, proportion=1.0)),
    "kinoform_zone_shrink": ("kinoform", dict(err=2e-8)),
    "kinoform_height_shrink": ("kinoform", dict(height=0.8, proportion=True)),
    "kinoform_zone_warping": ("kinoform", dict(beam_width=3e-7)),
}


def _lens(kind):
    return LensDesign(kind, f=0.1, R=1e-4, energy=E).build(GRID.build())


def _staircase(lens, n_zones=4):
    """Anchor points (radius, height) of a 3-step staircase across each of the outermost zones."""
    h = lens.height
    ms = np.arange(max(0, lens.zones - n_zones), lens.zones)
    edges = np.asarray(lens.zone_locations)
    points = [[(edges[m], 0), (edges[m] + (edges[m + 1] - edges[m]) / 4, h / 3),
               (edges[m] + 3 * (edges[m + 1] - edges[m]) / 4, 2 * h / 3), (edges[m + 1], h)] for m in ms]
    return dict(points=np.array(points), m=ms)


def test_every_model_is_covered():
    assert set(CASES) == set(ERROR_MODELS), "add a case here when adding an error model"


def test_namespace_and_registry_agree():
    for name, model in ERROR_MODELS.items():
        assert getattr(LensErrors, name) is model
        assert get_error(name) is model
        assert get_error(name.upper()) is model
    with pytest.raises(KeyError):
        get_error("no_such_error")


@pytest.mark.parametrize("name", sorted(CASES))
def test_model_changes_profile(name):
    kind, kwargs = CASES[name]
    lens = _lens(kind)
    ideal = lens.profile.copy()
    if callable(kwargs):  # arguments that depend on the lens
        kwargs = kwargs(lens)

    lens.add_error(ERROR_MODELS[name], **kwargs)

    assert lens.profile.shape == ideal.shape
    assert np.all(np.isfinite(lens.profile))
    assert not np.array_equal(lens.profile, ideal), f"{name} left the profile unchanged"


@pytest.mark.parametrize("name, kwargs", [
    ("cap_height", dict(h=1.0, proportion=True)),
    ("kinoform_sidewall_taper", dict(err=0.0, proportion=1.0)),
    ("kinoform_zone_shrink", dict(err=0.0)),
    ("periodic_etch", dict(err=0.0)),
    ("random_etch", dict(max_err=0.0, seed=1)),
])
def test_zero_error_keeps_profile(name, kwargs):
    lens = _lens("kinoform")
    ideal = lens.profile.copy()
    lens.add_error(ERROR_MODELS[name], **kwargs)
    np.testing.assert_allclose(lens.profile, ideal, rtol=0, atol=1e-12 * ideal.max())


def test_random_etch_is_reproducible():
    profiles = []
    for _ in range(2):
        lens = _lens("kinoform")
        lens.add_error(ERROR_MODELS["random_etch"], max_err=5e-8, distribution="gaussian", seed=42)
        profiles.append(lens.profile)
    np.testing.assert_array_equal(*profiles)

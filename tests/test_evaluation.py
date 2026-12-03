"""Checks on the layer between the optics and the studies: designs, config, runs, sweeps, saving."""
from pathlib import Path

import numpy as np
import pytest
import xraylib as xrl

from kinoform_sim.config import (DEFAULTS, design_from_config, errors_from_config, grid_from_config,
                                 load_config, values_from_config)
from kinoform_sim.evaluation.comparison import LensCase, compare_beams, compare_lenses
from kinoform_sim.evaluation.io import load_comparison, load_sweep, save_comparison, save_sweep
from kinoform_sim.evaluation.metrics import FWHM, focal_efficiency
from kinoform_sim.evaluation.runner import GridSpec, collect_metrics, focus
from kinoform_sim.evaluation.sweep import sweep_error
from kinoform_sim.optics import (FZP, AngularSpectrum, ConstantBeam, Kinoform, LensDesign,
                                 SimulationObject, XrayParabolicLens, get_error,
                                 kinoform_sidewall_taper, random_etch)

STUDIES = Path(__file__).resolve().parent.parent / "studies"
E, F, R = 8.0e3, 0.1, 1e-4
GRID = GridSpec(Lx=3e-4, Lz=10000, N=40000)


# ---- lens designs ---------------------------------------------------------

@pytest.mark.parametrize("kind, cls", [("kinoform", Kinoform), ("fzp", FZP), ("parabolic", XrayParabolicLens)])
def test_design_builds_same_lens_as_constructor(kind, cls):
    simulation = GRID.build()
    source = ConstantBeam(energy=E, simulation=simulation, z=0)
    n = xrl.Refractive_Index("Si", E / 1000, 2.329)
    if cls is XrayParabolicLens:
        direct = cls(f=F, R=R, n=n, simulation=simulation, z=0)
    else:
        direct = cls(wavelength=source.wavelength, f=F, R=R, n=n, simulation=simulation, z=0)

    built = LensDesign(kind, f=F, R=R, energy=E).build(GRID.build())

    assert type(built) is cls
    np.testing.assert_array_equal(built.profile, direct.profile)


def test_design_applies_errors_in_order():
    errors = [(kinoform_sidewall_taper, {"err": 2e-8}), (random_etch, {"max_err": 5e-8, "seed": 3})]
    design = LensDesign("kinoform", f=F, R=R, energy=E)

    by_hand = design.build(GRID.build())
    for model, kwargs in errors:
        by_hand.add_error(model, **kwargs)

    np.testing.assert_array_equal(design.build(GRID.build(), errors=errors).profile, by_hand.profile)


def test_design_rejects_unknown_type_and_option():
    with pytest.raises(KeyError):
        LensDesign("prism", f=F, R=R, energy=E).build(GRID.build())
    with pytest.raises(ValueError):
        LensDesign("parabolic", f=F, R=R, energy=E, options={"zone_height": 1e-5})


# ---- config ---------------------------------------------------------------

def test_config_layers(tmp_path):
    (tmp_path / "baseline.yaml").write_text("lens: {f: 0.5}\ngrid: {N: 1234}\n")
    study = tmp_path / "study"
    study.mkdir()
    (study / "config.yaml").write_text("lens: {R: 5e-5}\nsweep: {param: err, start: 0, stop: 1e-7, num: 3}\n")

    config = load_config(study / "config.yaml", overrides={"grid": {"dim": 2}})

    assert config["lens"]["f"] == 0.5                     # from the baseline one folder up
    assert config["lens"]["R"] == 5e-5                    # from the study; "5e-5" must parse as a number
    assert config["lens"]["material"] == DEFAULTS["lens"]["material"]   # built-in default
    assert (config["grid"]["N"], config["grid"]["dim"]) == (1234, 2)   # override wins
    np.testing.assert_allclose(values_from_config(config["sweep"]), [0, 5e-8, 1e-7])

    grid, design = grid_from_config(config), design_from_config(config)
    assert (grid.N, grid.dim, grid.Ly) == (1234, 2, grid.Lx)
    assert (design.f, design.R, design.energy) == (0.5, 5e-5, 8000.0)


def test_config_values_log_and_errors():
    np.testing.assert_allclose(values_from_config({"start": 1e-8, "stop": 1e-6, "num": 3, "scale": "log"}),
                               [1e-8, 1e-7, 1e-6])
    errors = errors_from_config([{"model": "random_etch", "max_err": 5e-9, "seed": 1}])
    assert errors == [(random_etch, {"max_err": 5e-9, "seed": 1})]


def test_design_override_drops_options_of_other_lens_type():
    config = {"beam": {"energy": E}, "lens": {**DEFAULTS["lens"], "zone_height": 2e-5}}
    assert design_from_config(config).options == {"zone_height": 2e-5}
    assert design_from_config(config, {"type": "parabolic"}).options == {}


@pytest.mark.parametrize("path", sorted(STUDIES.glob("*/*.yaml")), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_study_config_is_valid(path):
    """Every shipped study config loads, and what it names exists."""
    config = load_config(path)
    grid_from_config(config)
    design_from_config(config)
    for lens in config.get("designs", []) + config.get("lenses", []) + config.get("cases", []):
        spec = {k: v for k, v in lens.items() if k not in ("errors", "display_zones", "aspect_ratio",
                                                           "ideal_aspect_ratio", "spectrum")}
        design_from_config(config, spec)
        errors_from_config(lens.get("errors"))
    if "error" in config:
        import inspect
        model = get_error(config["error"])
        accepted = inspect.signature(model).parameters
        for key in [config["sweep"]["param"], *config.get("error_kwargs", {})]:
            assert key in accepted, f"{config['error']} has no argument {key!r}"
        assert len(values_from_config(config["sweep"])) > 0


def test_every_study_has_a_runner():
    folders = [p for p in STUDIES.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))]
    assert folders
    for folder in folders:
        assert (folder / "run.py").is_file(), f"{folder.name} has no run.py"


# ---- focusing -------------------------------------------------------------

def test_focus_matches_manual_steps():
    design = LensDesign("kinoform", f=F, R=R, energy=E)

    simulation = GRID.build()
    wave, P_in = focus(design.build(simulation), AngularSpectrum(simulation), E)

    sim = SimulationObject(Lx=GRID.Lx, Nx=GRID.N, Lz=GRID.Lz)
    source = ConstantBeam(energy=E, simulation=sim, z=0)
    lens = Kinoform(wavelength=source.wavelength, f=F, R=R, n=design.refractive_index(), simulation=sim, z=0)
    source.filter(lens)
    lens.transform(source)
    source.propagate(lens.f, AngularSpectrum(sim))

    np.testing.assert_array_equal(wave.field, source.field)
    metrics = collect_metrics(P_in, wave, lens, "k")
    assert 0.7 < metrics["eff"] < 0.9          # an ideal kinoform puts most of the power in the focus
    assert 0.5 < metrics["fwhm"] / (design.wavelength * F / (2 * R)) < 1.5   # diffraction-limited spot


def test_kinoform_beats_zone_plate_beats_parabolic_aperture():
    cases = [LensCase(kind, LensDesign(kind, f=F, R=R, energy=E)) for kind in ("parabolic", "fzp", "kinoform")]
    result = compare_lenses(cases, GRID, reference=cases[-1].design)
    eff = {m["label"]: m["eff"] for m in result.metrics}
    assert eff["kinoform"] > eff["fzp"] > 0.2
    assert set(result.entries) == {"parabolic", "fzp", "kinoform"}


def test_polychromatic_beam_blurs_the_focus():
    case = LensCase("Kinoform", LensDesign("kinoform", f=F, R=R, energy=E))
    result = compare_beams(case, GRID.replace(precision="single"), spread_pct=1.0, n_samples=7)
    mono, poly = result.metrics
    assert poly["I_max"] < mono["I_max"]
    assert poly["eff"] < mono["eff"]


# ---- sweeps and saving ----------------------------------------------------

@pytest.fixture(scope="module")
def taper_sweep():
    designs = [LensDesign("kinoform", f=F, R=R, energy=E, label="hi"),
               LensDesign("kinoform", f=1.0, R=5e-5, energy=E, label="lo")]
    return sweep_error(designs, GRID, kinoform_sidewall_taper, "err", np.linspace(0, 1e-7, 4),
                       error_kwargs={"proportion": 1.0}, metrics=(focal_efficiency, FWHM),
                       keep_profiles=2, name="Taper", verbose=False)


def test_sweep_shape_and_trend(taper_sweep):
    r = taper_sweep
    assert [s.design for s in r.series] == ["hi", "lo"]
    hi = r.by_design("hi")
    assert hi.values["focal_efficiency"].shape == (4,)
    # zero error reproduces the error-free reference, and the taper costs efficiency
    assert hi.values["focal_efficiency"][0] == pytest.approx(hi.reference["focal_efficiency"], rel=1e-12)
    assert hi.values["focal_efficiency"][-1] < 0.6 * hi.values["focal_efficiency"][0]
    assert hi.profiles["intensity"].shape == (2, GRID.N)


def test_sweep_roundtrip(taper_sweep, tmp_path):
    save_sweep(taper_sweep, tmp_path)
    loaded = load_sweep(tmp_path)
    assert (loaded.name, loaded.error, loaded.param, loaded.metrics) == ("Taper", "kinoform_sidewall_taper", "err", ["focal_efficiency", "FWHM"])
    np.testing.assert_array_equal(loaded.err_values, taper_sweep.err_values)
    for a, b in zip(loaded.series, taper_sweep.series):
        assert (a.design, a.energy) == (b.design, b.energy)
        assert a.reference == pytest.approx(b.reference)
        for metric in loaded.metrics:
            np.testing.assert_array_equal(a.values[metric], b.values[metric])
        np.testing.assert_array_equal(a.profiles["intensity"], b.profiles["intensity"])
        assert a.profiles["indices"] == b.profiles["indices"]


def test_sweep_plots(taper_sweep, tmp_path):
    from kinoform_sim.plotting.sweeps import (combined_entry, plot_sweep_row, plot_sweep_slices,
                                              plot_sweep_split, plot_sweeps_combined)
    plot = {"xlabel": "Taper [nm]", "x_scale_factor": 1e9}
    plot_sweep_row(taper_sweep, tmp_path / "row.png", plot)
    plot_sweep_split(taper_sweep, tmp_path / "split.png", plot)
    plot_sweep_slices(taper_sweep, tmp_path / "slices.png", plot)
    plot_sweeps_combined([combined_entry(taper_sweep, plot)] * 2, tmp_path / "combined.png")
    for name in ("row", "split", "slices", "combined"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_comparison_roundtrip(tmp_path):
    cases = [LensCase(kind, LensDesign(kind, f=F, R=R, energy=E)) for kind in ("fzp", "kinoform")]
    result = compare_lenses(cases, GRID, reference=cases[-1].design)
    save_comparison(result, tmp_path)
    meta, cuts = load_comparison(tmp_path)
    assert [m["label"] for m in meta["metrics"]] == ["fzp", "kinoform"]
    assert meta["metrics"][1]["eff"] == pytest.approx(result.metrics[1]["eff"])
    x, I = cuts["kinoform"]
    assert x.shape == I.shape == (GRID.N,)
    assert abs(x[np.argmax(I)]) < 1e-8          # the focus is on the axis

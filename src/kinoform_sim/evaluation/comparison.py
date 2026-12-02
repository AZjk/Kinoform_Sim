"""Side-by-side comparisons at the focal plane: several lenses, or one lens under several beams.

Both comparisons first focus an ideal kinoform to size a zoomed window around the
focus (:func:`~kinoform_sim.evaluation.runner.focal_window`), then evaluate every case
on that window with the scaled angular spectrum propagator.
"""
from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..optics import LensDesign, ScaledAngularSpectrum
from .runner import FocalWindow, GridSpec, collect_metrics, focal_window, focus, print_comparison

__all__ = ["LensCase", "ComparisonResult", "compare_lenses", "make_spectrum", "check_spectral_sampling",
           "compare_beams", "run_lens_comparison", "run_beam_comparison"]


@dataclass
class LensCase:
    """One lens in a comparison: a design, its fabrication errors, and how to show it."""
    name: str
    design: LensDesign
    errors: list = field(default_factory=list)
    display_zones: int | None = None  # outer zones shown in the profile plot (None = all)


@dataclass
class ComparisonResult:
    """Outcome of a comparison.

    metrics: one dict per case (see :func:`~kinoform_sim.evaluation.runner.collect_metrics`)
    entries: name -> (focal_wave, lens, plot_labels), the input of the comparison plots
    window:  the zoomed focal window all cases share
    """
    metrics: list
    entries: dict
    window: FocalWindow


def _plot_labels(name, window: FocalWindow, metrics: dict, display_zones=None):
    return {
        "label": name,
        "extent": window.extent,
        "xlabel": r"x $[\mu m]$",
        "xlim": None,
        "xscale": "linear",
        "x_scale_factor": 1e6,
        "ylabel": r"y $[\mu m]$",
        "ylim": (0, 1.5 * window.reference.get("I_max", 1.)),
        "yscale": "linear",
        "y_scale_factor": 1e6,
        "zones": display_zones,
        "title": rf"{name}",
        "fwhm": metrics.get("fwhm"),
    }


def compare_lenses(cases: list[LensCase], grid: GridSpec, reference: LensDesign, w0=None) -> ComparisonResult:
    """Focus the same beam through each lens in `cases` and collect its metrics.

    `reference` is the prescription whose ideal focus sizes the shared window. That
    reference run uses half the resolution in double precision.
    """
    print("Comparing Lenses...")
    print(f"Refractive index n = {reference.refractive_index()}")
    print(f"Energy = {reference.energy} eV, f = {reference.f} m, R = {reference.R} m")

    window = focal_window(reference, grid.replace(N=grid.N // 2, precision="double"), w0=w0)
    _report_zoom(window, grid)

    metrics, entries = [], {}
    for case in cases:
        simulation = grid.build()
        propagator = ScaledAngularSpectrum(simulation, Rx=window.Rx, Ry=window.Ry)
        lens = case.design.build(simulation, errors=case.errors)
        wave, P_in = focus(lens, propagator, case.design.energy, w0=w0)

        m = collect_metrics(P_in, wave, lens, case.name)
        metrics.append(m)
        entries[case.name] = (wave, lens, _plot_labels(case.name, window, m, case.display_zones))

    print_comparison(metrics)
    return ComparisonResult(metrics=metrics, entries=entries, window=window)


def make_spectrum(E0, spread_pct, n_samples):
    '''
    Evenly spaced energies over E0*(1 +/- spread_pct/100) with flat weights.
    '''
    offsets = np.linspace(-spread_pct, spread_pct, n_samples) if n_samples > 1 else np.zeros(1)
    return E0*(1 + offsets/100), np.ones(n_samples)


def check_spectral_sampling(wavelength, f, R, spread_pct, n_samples):
    '''
    Warn if neighbouring energies focus further apart than the depth of focus,
    using the refractive worst case f ~ E^2. The summed focal spot then depends
    on where the samples happen to land instead of representing the bandwidth.
    '''
    if n_samples < 2 or spread_pct == 0: return
    focal_step = 2*f*(2*spread_pct/100)/(n_samples-1)
    depth_of_focus = 2*wavelength*(f/(2*R))**2
    if focal_step > depth_of_focus:
        needed = int(np.ceil(4*f*(spread_pct/100)/depth_of_focus)) + 1
        print(f"[WARNING: under-sampled spectrum (focal step {focal_step:.3e} m > depth of focus "
              f"{depth_of_focus:.3e} m). Use about {needed} or more energy samples.")


def check_beam(E0, spread_pct, n_samples):
    if E0 <= 0: raise ValueError("Central energy must be positive")
    if not 0 <= spread_pct < 100: raise ValueError("Energy spread must be in [0, 100) %")
    if n_samples < 1: raise ValueError("Need at least one energy sample")


def compare_beams(case: LensCase, grid: GridSpec, spread_pct, n_samples, w0=None) -> ComparisonResult:
    """Focus a monochromatic and a polychromatic beam through the same lens.

    The polychromatic beam is `n_samples` energies spread evenly over the design energy
    +/- `spread_pct` %. One lens serves both beams, so its errors (including random
    ones) are identical.
    """
    design = case.design
    E0 = design.energy
    check_beam(E0, spread_pct, n_samples)
    print(f"Comparing monochromatic and polychromatic beams through {case.name}...")

    energies, weights = make_spectrum(E0, spread_pct, n_samples)
    print(f"Design refractive index n = {design.refractive_index()}")
    print(f"Energy = {E0} eV +/- {spread_pct}% ({energies[0]:.2f}-{energies[-1]:.2f} eV, {n_samples} samples), "
          f"f = {design.f} m, R = {design.R} m")
    check_spectral_sampling(design.wavelength, design.f, design.R, spread_pct, n_samples)

    # an ideal monochromatic focus sets a shared window and y-limit
    window = focal_window(design, grid, w0=w0)
    _report_zoom(window, grid)

    simulation = grid.build()
    propagator = ScaledAngularSpectrum(simulation, Rx=window.Rx, Ry=window.Ry)
    lens = design.build(simulation, errors=case.errors)

    beams = {"Mono": (None, None), f"Poly +/-{spread_pct:g}%": (energies, weights)}
    metrics, entries = [], {}
    for beam_label, (beam_energies, beam_weights) in beams.items():
        wave, P_in = focus(lens, propagator, E0, w0=w0, energies=beam_energies, weights=beam_weights)
        m = collect_metrics(P_in, wave, lens, beam_label, design.wavelength)
        metrics.append(m)

        name = f"{case.name} {beam_label}"
        entries[name] = (wave, lens, _plot_labels(name, window, m, case.display_zones))

    print_comparison(metrics)
    return ComparisonResult(metrics=metrics, entries=entries, window=window)


def _report_zoom(window: FocalWindow, grid: GridSpec):
    if grid.dim == 2:
        print(f"Zooming by: {window.Rx:3f}, {window.Ry:3f}")
    else:
        print(f"Zooming by: {window.Rx:3f}")


# ---------------------------------------------------------------------------
# config-driven entry points used by the study scripts
# ---------------------------------------------------------------------------

def _case_from_config(config: dict, lens: dict | None, default_name=None) -> LensCase:
    from ..config import design_from_config, errors_from_config

    lens = dict(lens or {})
    errors = errors_from_config(lens.pop("errors", None))
    display_zones = lens.pop("display_zones", None)
    design = design_from_config(config, lens)
    return LensCase(name=design.label or default_name or design.name, design=design,
                    errors=errors, display_zones=display_zones)


def _timed(func, *args, **kwargs):
    start = time.time(); tracemalloc.start()
    result = func(*args, **kwargs)
    elapsed = time.time() - start; _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Simulation took {elapsed:3f} seconds, with peak memory usage of {peak/10**9:3f} GB.")
    return result


def run_lens_comparison(config: dict, outdir) -> ComparisonResult:
    """Compare the lenses listed under ``lenses:`` in `config`; write metrics and a figure to `outdir`."""
    from ..config import design_from_config, grid_from_config, save_config
    from ..plotting.comparison import plot_lens_comparison_1D, plot_lens_comparison_2D
    from .io import save_comparison

    outdir = Path(outdir)
    grid = grid_from_config(config)
    cases = [_case_from_config(config, lens, default_name=f"Lens {i+1}")
             for i, lens in enumerate(config["lenses"])]
    plot = config.get("plot", {})

    result = _timed(compare_lenses, cases, grid, reference=design_from_config(config),
                    w0=config["beam"].get("w0"))
    save_comparison(result, outdir)
    save_config(config, outdir / "config_used.yaml")

    mark_fwhm = plot.get("mark_fwhm", True)
    if grid.dim == 1:
        out = outdir / "lens_comparison_1D.png"
        plot_lens_comparison_1D(result.entries, out, mark_fwhm=mark_fwhm)
    else:
        extend = plot.get("extend", False)
        out = outdir / f"lens_comparison_{'3D' if extend else '2D'}.png"
        plot_lens_comparison_2D(result.entries, out, extend=extend, mark_fwhm=mark_fwhm)
    print(f"Saved comparison figure to {out}")
    return result


def run_beam_comparison(config: dict, outdir) -> ComparisonResult:
    """Compare a monochromatic and a polychromatic beam (``spectrum:`` in `config`) through one lens."""
    from ..config import grid_from_config, save_config
    from ..plotting.comparison import plot_beam_comparison_1D, plot_beam_comparison_2D
    from .io import save_comparison

    outdir = Path(outdir)
    grid = grid_from_config(config)
    lens = {key: config["lens"][key] for key in ("errors", "display_zones") if key in config["lens"]}
    case = _case_from_config(config, lens)
    spectrum = config["spectrum"]
    spread_pct, n_samples = float(spectrum["spread_pct"]), int(spectrum.get("samples", 7))
    plot = config.get("plot", {})

    result = _timed(compare_beams, case, grid, spread_pct, n_samples, w0=config["beam"].get("w0"))
    save_comparison(result, outdir)
    save_config(config, outdir / "config_used.yaml")

    mark_fwhm = plot.get("mark_fwhm", True)
    if grid.dim == 1:
        out = outdir / f"polychromatic_comparison_1D_{spread_pct:g}pct.png"
        plot_beam_comparison_1D(result.entries, out, mark_fwhm=mark_fwhm)
    else:
        extend = plot.get("extend", False)
        out = outdir / f"polychromatic_comparison_{'3D' if extend else '2D'}_{spread_pct:g}pct.png"
        plot_beam_comparison_2D(result.entries, out, extend=extend, mark_fwhm=mark_fwhm)
    print(f"Saved comparison figure to {out}")
    return result

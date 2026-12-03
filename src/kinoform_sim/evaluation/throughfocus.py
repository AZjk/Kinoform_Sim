"""Through-focus scans: the focus measured on a series of planes around the design focal plane.

Every other study looks at z = f only. A lens with fabrication errors, or a beam with
bandwidth, may focus somewhere else, so a spot that looks degraded at z = f can simply
be shifted. A scan gives the best focus, the focal shift and the depth of focus.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..optics import LensDesign, ScaledAngularSpectrum
from .comparison import LensCase, make_spectrum
from .runner import FocalWindow, GridSpec, collect_metrics, focal_window, illuminate

__all__ = ["depth_of_focus", "ThroughFocusScan", "through_focus", "run_through_focus"]

_PLANE_METRICS = ("fwhm", "I_max", "eff")


def depth_of_focus(design: LensDesign):
    """Diffraction-limited depth of focus 2*lambda*(f/2R)^2 [m]; the natural unit of a scan."""
    return 2 * design.wavelength * (design.f / (2 * design.R))**2


@dataclass
class ThroughFocusScan:
    """One lens and beam, scanned through focus.

    z:        plane positions measured from the lens [m]; the design focal plane is z = f
    f:        design focal length [m]
    curves:   "fwhm", "I_max", "eff" -> array with one entry per plane
    x, intensity: transverse coordinate [m] and the central intensity cut on every plane,
              shape (len(z), len(x)); thinned for storage
    nominal:  metrics on the design focal plane
    best:     metrics on the plane of highest peak intensity, plus its position "z"
    focal_shift:    best["z"] - f [m]
    depth_of_focus: full width at half maximum of the peak intensity along z [m];
              nan when the scan is too short to contain both half-maximum points
    """
    name: str
    z: np.ndarray
    f: float
    curves: dict
    x: np.ndarray
    intensity: np.ndarray
    nominal: dict = field(default_factory=dict)
    best: dict = field(default_factory=dict)
    focal_shift: float = np.nan
    depth_of_focus: float = np.nan


def _refine_peak(z, values):
    """Position of the maximum of `values`, refined with a parabola through its three highest points."""
    i = int(np.nanargmax(values))
    if i == 0 or i == len(z) - 1 or not np.all(np.isfinite(values[i-1:i+2])):
        return float(z[i])
    a, b, c = values[i-1], values[i], values[i+1]
    denominator = a - 2*b + c
    if denominator == 0:
        return float(z[i])
    return float(z[i] + 0.5 * (a - c) / denominator * (z[i+1] - z[i]))


def _axial_fwhm(z, values):
    """Full width at half maximum of `values` along z, or nan if a half-maximum point is outside the scan."""
    i = int(np.nanargmax(values))
    half = values[i] / 2

    def crossing(indices):
        previous = i
        for j in indices:
            if not np.isfinite(values[j]):
                return np.nan
            if values[j] <= half:
                # linear interpolation between the last point above and the first below
                return z[previous] + (half - values[previous]) * (z[j] - z[previous]) / (values[j] - values[previous])
            previous = j
        return np.nan

    left, right = crossing(range(i - 1, -1, -1)), crossing(range(i + 1, len(z)))
    return float(right - left)


def through_focus(case: LensCase, grid: GridSpec, z_values, window: FocalWindow, w0=None,
                  energies=None, weights=None, max_points=512, verbose=True,
                  slice_thickness=None, flat_side="upstream", full_width=False, z_nominal=None,
                  **beam) -> ThroughFocusScan:
    """Scan the focus of one lens over the planes `z_values` [m from the lens entrance plane].

    The beam passes through the lens once; that field is then propagated to each plane
    separately, on the zoomed `window` (see :func:`~kinoform_sim.evaluation.runner.focal_window`).
    `energies` and `weights` make the beam polychromatic. Up to `max_points` samples of
    each intensity cut are kept. `slice_thickness` replaces the thin-lens model by the
    multislice one, and `tilt`, `source_distance`, `angles` and `angle_weights` are
    passed on to :func:`~kinoform_sim.evaluation.runner.illuminate`. `full_width`
    measures the FWHM on both sides of the peak (see
    :func:`~kinoform_sim.evaluation.runner.collect_metrics`). The "nominal" metrics and
    the focal shift refer to the plane `z_nominal`, by default the design focal plane f.
    """
    design = case.design
    z_values = np.asarray(z_values, dtype=float)
    simulation = grid.build()
    propagator = ScaledAngularSpectrum(simulation, Rx=window.Rx, Ry=window.Ry)
    lens = design.build(simulation, errors=case.errors)

    wave, P_in = illuminate(lens, design.energy, w0=w0, energies=energies, weights=weights,
                            slice_thickness=slice_thickness, flat_side=flat_side, **beam)
    behind_lens, z_lens = wave.field.copy(), wave.z
    travelled = z_lens - lens.z            # 0 for a thin lens, the lens thickness otherwise

    def measure(z):
        # propagation overwrites the field, so every plane starts again from the lens
        wave.field, wave.z = behind_lens.copy(), z_lens
        wave.propagate(z - travelled if travelled else z, propagator)
        metrics = collect_metrics(P_in, wave, lens, case.name, design.wavelength, full_width=full_width)
        return {key: float(metrics[key]) for key in _PLANE_METRICS}

    def central_cut():
        I = np.asarray(wave.intensity())
        if wave.dim == 1:
            return np.asarray(wave.grid) * wave.Rx, I
        X, _ = wave.grid
        return np.asarray(X[I.shape[0] // 2, :]) * wave.Rx, I[I.shape[0] // 2, :]

    curves = {key: np.zeros(len(z_values)) for key in _PLANE_METRICS}
    cuts, x, stride = [], None, 1
    for i, z in enumerate(z_values):
        metrics = measure(z)
        for key in _PLANE_METRICS:
            curves[key][i] = metrics[key]
        x_full, I = central_cut()
        if x is None:
            stride = max(1, len(x_full) // max_points)
            x = x_full[::stride]
        cuts.append(I[::stride].astype(np.float32))
        if verbose and (i % 20 == 0 or i == len(z_values) - 1):
            print(f"  [{case.name}] plane {i+1}/{len(z_values)}  z-f={z-design.f:+.3e} m  I_max={metrics['I_max']:.3e}")

    scan = ThroughFocusScan(name=case.name, z=z_values, f=design.f, curves=curves, x=x,
                            intensity=np.array(cuts))
    z_best = _refine_peak(z_values, curves["I_max"])
    z_nominal = design.f if z_nominal is None else float(z_nominal)
    scan.nominal = measure(z_nominal)
    scan.best = {"z": z_best, **measure(z_best)}
    scan.focal_shift = z_best - z_nominal
    scan.depth_of_focus = _axial_fwhm(z_values, curves["I_max"])
    return scan


def summary_rows(scans) -> list[dict]:
    """One row per scan: where the best focus is and what is gained by going there."""
    rows = []
    for s in scans:
        rows.append({
            "case": s.name,
            "focal_shift": s.focal_shift,
            "depth_of_focus": s.depth_of_focus,
            **{f"{key}_nominal": s.nominal[key] for key in _PLANE_METRICS},
            **{f"{key}_best": s.best[key] for key in _PLANE_METRICS},
        })
    return rows


def print_summary(scans):
    header = (f"{'Case':<22}{'shift [um]':>12}{'DOF [um]':>11}"
              f"{'FWHM [nm] f / best':>22}{'I_max f / best':>24}{'eff f / best':>18}")
    print("=" * len(header)); print(header); print("-" * len(header))
    for s in scans:
        print(f"{s.name:<22}{s.focal_shift*1e6:>12.2f}{s.depth_of_focus*1e6:>11.1f}"
              f"{s.nominal['fwhm']*1e9:>12.1f} /{s.best['fwhm']*1e9:>8.1f}"
              f"{s.nominal['I_max']:>13.4g} /{s.best['I_max']:>9.4g}"
              f"{s.nominal['eff']:>10.3f} /{s.best['eff']:>6.3f}")
    print("=" * len(header))


def run_through_focus(config: dict, outdir) -> list[ThroughFocusScan]:
    """Scan every case listed under ``cases:`` in `config`; write the numbers and a figure to `outdir`.

    ``scan:`` sets the planes: ``num`` planes over f +/- ``half_range`` [m], or
    +/- ``half_range_dof`` depths of focus; ``widths`` is the transverse window in units
    of the ideal FWHM. A case may give ``errors``, lens fields, and a ``spectrum``
    (``spread_pct``, ``samples``) for a polychromatic beam.
    """
    from ..config import design_from_config, errors_from_config, grid_from_config, save_config
    from ..plotting.throughfocus import plot_through_focus
    from .io import save_through_focus

    outdir = Path(outdir)
    grid = grid_from_config(config)
    reference = design_from_config(config)
    scan_cfg = config.get("scan", {})

    half_range = scan_cfg.get("half_range")
    if half_range is None:
        half_range = scan_cfg.get("half_range_dof", 5) * depth_of_focus(reference)
    z_values = reference.f + np.linspace(-half_range, half_range, int(scan_cfg.get("num", 101)))
    print(f"Scanning f = {reference.f} m +/- {half_range:.3e} m in {len(z_values)} planes "
          f"(ideal depth of focus {depth_of_focus(reference):.3e} m)")

    window = focal_window(reference, grid, w0=config["beam"].get("w0"), widths=scan_cfg.get("widths", 30))

    scans = []
    for entry in config["cases"]:
        entry = dict(entry)
        name = entry.pop("name")
        errors = errors_from_config(entry.pop("errors", None))
        spectrum = entry.pop("spectrum", None)
        case = LensCase(name=name, design=design_from_config(config, entry), errors=errors)

        energies = weights = None
        if spectrum:
            energies, weights = make_spectrum(case.design.energy, float(spectrum["spread_pct"]),
                                              int(spectrum.get("samples", 7)))
        scans.append(through_focus(case, grid, z_values, window, w0=config["beam"].get("w0"),
                                   energies=energies, weights=weights))

    print_summary(scans)
    save_through_focus(scans, outdir)
    save_config(config, outdir / "config_used.yaml")
    plot_through_focus(scans, outdir / "through_focus.png")
    return scans

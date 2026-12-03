"""Lens tilt: what happens when the optical axis of the lens is not parallel to the beam.

A thin lens does not notice a small tilt: the focus stays on the ray through the centre
of the lens. A real lens has depth, and a tilted beam crosses each zone obliquely, by
``thickness * tilt`` sideways between the front and the back of the lens. For zones
100 times deeper than they are wide, a tilt of a few mrad is enough to smear a zone.

:func:`tilt_sweep` follows one lens over a series of tilt angles with two models:

- "projected":  a thin lens with the thickness a straight ray crosses in the tilted lens
- "multislice": the wave propagated through the tilted structure

and, since a thick lens is not the same from both sides, with the lens reversed.
Every point is a through-focus scan, so that a focal shift is not counted as a loss.
A tilted lens gives a lopsided focus (coma), so the FWHM is measured on both sides of
the peak here (:func:`~kinoform_sim.evaluation.metrics.full_width_half_maximum`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..optics import lens_thickness
from .comparison import LensCase
from .runner import GridSpec, focal_window
from .throughfocus import depth_of_focus, through_focus
from .tolerance import crossing

__all__ = ["MODELS", "TiltSweep", "tilt_sweep", "tilt_tolerances", "print_summary", "run_lens_tilt"]

MODELS = ("projected", "multislice", "multislice_reversed")
_KEYS = ("eff", "I_max", "fwhm")


@dataclass
class TiltSweep:
    """One lens over a series of tilt angles.

    tilts:   angles between the lens axis and the beam [rad]
    models:  model name (see :data:`MODELS`) -> {"nominal": {...}, "best": {...},
             "focal_shift": array}; "nominal" and "best" map "eff", "I_max" and "fwhm"
             to one value per tilt, at the design focal plane and at best focus
    """
    name: str
    tilts: np.ndarray
    thickness: float
    slice_thickness: float
    flat_side: str
    pivot: float
    design: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)


def tilt_sweep(case: LensCase, grid: GridSpec, tilts, slice_thickness=1e-7, flat_side="upstream", pivot=0.5,
               reverse=True, half_range=None, half_range_dof=1.5, num=21, widths=30, w0=None,
               verbose=True) -> TiltSweep:
    """Scan the focus of `case` for every angle in `tilts` [rad], with each lens model.

    `pivot` is the depth the lens rotates about (fraction of its thickness, 0 = the
    side facing the beam when the flat side is upstream). The reversed lens rotates
    about the same physical point, and its planes are measured from that point too:
    turning a lens of thickness T around moves its pivot by (1 - 2 pivot) T along the
    beam, which is 6.5 mm for a refractive lens pivoting about its apex. The
    through-focus range is f +/- `half_range` [m], or +/- `half_range_dof`
    diffraction-limited depths of focus.
    """
    design = case.design
    tilts = np.asarray(tilts, dtype=float)
    if half_range is None:
        half_range = half_range_dof * depth_of_focus(design)
    z = design.f + np.linspace(-half_range, half_range, int(num))
    window = focal_window(design, grid, w0=w0, widths=widths)
    thickness = lens_thickness(design.build(grid.build(), errors=case.errors))

    other_side = "downstream" if flat_side == "upstream" else "upstream"
    settings = {"projected": dict(flat_side=flat_side, pivot=pivot, depth_step=slice_thickness),
                "multislice": dict(flat_side=flat_side, pivot=pivot, slice_thickness=slice_thickness)}
    offsets = {"projected": 0.0, "multislice": 0.0}
    if reverse:
        settings["multislice_reversed"] = dict(flat_side=other_side, pivot=1.0 - pivot,
                                               slice_thickness=slice_thickness)
        offsets["multislice_reversed"] = (1.0 - 2.0 * pivot) * thickness

    sweep = TiltSweep(name=case.name, tilts=tilts, thickness=thickness, slice_thickness=slice_thickness,
                      flat_side=flat_side, pivot=pivot,
                      design={"f": design.f, "R": design.R, "energy": design.energy, "kind": design.name})
    for model, kwargs in settings.items():
        nominal = {key: np.zeros(len(tilts)) for key in _KEYS}
        best = {key: np.zeros(len(tilts)) for key in _KEYS}
        shift = np.zeros(len(tilts))
        for i, tilt in enumerate(tilts):
            scan = through_focus(case, grid, z + offsets[model], window, w0=w0, verbose=False, tilt=float(tilt),
                                 full_width=True, z_nominal=design.f + offsets[model], **kwargs)
            for key in _KEYS:
                nominal[key][i], best[key][i] = scan.nominal[key], scan.best[key]
            shift[i] = scan.focal_shift
        sweep.models[model] = {"nominal": nominal, "best": best, "focal_shift": shift}
        if verbose:
            print(f"  [{case.name}] {model:<20} efficiency at best focus "
                  f"{best['eff'][0]:.4f} -> {best['eff'][-1]:.4f} at {tilts[-1]*1e3:.3g} mrad")
    return sweep


def tilt_tolerances(sweep: TiltSweep, efficiency_change=-0.10, fwhm_change=0.10, plane="best") -> list[dict]:
    """Tilt at which the efficiency has dropped and the FWHM has grown by the given fractions.

    One row per model, relative to the same model without tilt. See
    :func:`~kinoform_sim.evaluation.tolerance.crossing` for the meaning of the status.
    """
    rows = []
    for model, data in sweep.models.items():
        eff, fwhm = data[plane]["eff"], data[plane]["fwhm"]
        tol_eff, status_eff = crossing(sweep.tilts, eff, eff[0] * (1 + efficiency_change), rising=False)
        tol_fwhm, status_fwhm = crossing(sweep.tilts, fwhm, fwhm[0] * (1 + fwhm_change), rising=True)
        rows.append({"lens": sweep.name, "model": model, "plane": plane,
                     "efficiency_tolerance": tol_eff, "efficiency_status": status_eff,
                     "fwhm_tolerance": tol_fwhm, "fwhm_status": status_fwhm,
                     "efficiency_untilted": float(eff[0]), "fwhm_untilted": float(fwhm[0])})
    return rows


def _mark(value, status):
    return f"{'>' if status == 'beyond' else ''}{value*1e3:.2f}"


def print_summary(sweeps):
    header = f"{'Lens':<26}{'model':<22}{'T [um]':>9}{'eff untilted':>14}{'eff -10% [mrad]':>18}{'FWHM +10% [mrad]':>19}"
    print("=" * len(header)); print(header); print("-" * len(header))
    for sweep in sweeps:
        for row in tilt_tolerances(sweep):
            print(f"{row['lens']:<26}{row['model']:<22}{sweep.thickness*1e6:>9.1f}{row['efficiency_untilted']:>14.4f}"
                  f"{_mark(row['efficiency_tolerance'], row['efficiency_status']):>18}"
                  f"{_mark(row['fwhm_tolerance'], row['fwhm_status']):>19}")
    print("=" * len(header))


def run_lens_tilt(config: dict, outdir):
    """Run the tilt sweeps described by `config`; write the numbers and a figure to `outdir`.

    ``tilt:`` gives the angles [rad] (``start``/``stop``/``num`` or ``values``);
    ``multislice:`` gives ``slice_thickness`` [m], ``flat_side`` and ``pivot``;
    ``scan:`` the through-focus range (``half_range`` [m] or ``half_range_dof``,
    ``num``, ``widths``). ``cases:`` lists the lenses as in the through-focus study; a
    case may override ``tilt``, ``slice_thickness``, ``pivot``, ``reverse`` and the
    ``scan`` settings, which thick refractive lenses need.
    """
    import json

    from ..config import design_from_config, errors_from_config, grid_from_config, save_config, values_from_config
    from ..plotting.alignment import plot_lens_tilt
    from .io import _plain

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    grid = grid_from_config(config)
    w0 = config["beam"].get("w0")
    settings = config.get("multislice", {})

    sweeps = []
    for entry in config["cases"]:
        entry = dict(entry)
        name = entry.pop("name")
        errors = errors_from_config(entry.pop("errors", None))
        tilts = values_from_config({**config["tilt"], **(entry.pop("tilt", None) or {})})
        scan = {**config.get("scan", {}), **(entry.pop("scan", None) or {})}
        dz = float(entry.pop("slice_thickness", settings.get("slice_thickness", 1e-7)))
        pivot = float(entry.pop("pivot", settings.get("pivot", 0.5)))
        reverse = bool(entry.pop("reverse", True))
        case = LensCase(name=name, design=design_from_config(config, entry), errors=errors)
        print(f"Tilt sweep of {name}: {len(tilts)} angles up to {tilts.max()*1e3:.3g} mrad, slices of {dz*1e9:.0f} nm")
        sweeps.append(tilt_sweep(case, grid, tilts, slice_thickness=dz,
                                 flat_side=settings.get("flat_side", "upstream"), pivot=pivot, reverse=reverse,
                                 half_range=scan.get("half_range"), half_range_dof=scan.get("half_range_dof", 1.5),
                                 num=scan.get("num", 21), widths=scan.get("widths", 30), w0=w0))
    print_summary(sweeps)

    data = [{"name": s.name, "tilts": s.tilts, "thickness": s.thickness, "slice_thickness": s.slice_thickness,
             "flat_side": s.flat_side, "pivot": s.pivot, "design": s.design, "models": s.models,
             "tolerances": tilt_tolerances(s), "tolerances_at_f": tilt_tolerances(s, plane="nominal")}
            for s in sweeps]
    with open(outdir / "lens_tilt.json", "w") as file:
        json.dump(_plain(data), file, indent=1)
    print(f"Saved tilt data to {outdir / 'lens_tilt.json'}")
    save_config(config, outdir / "config_used.yaml")
    plot_lens_tilt(sweeps, outdir / "lens_tilt.png")
    return sweeps

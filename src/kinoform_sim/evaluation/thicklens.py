"""Check of the thin-lens model against a multislice (thick-lens) calculation.

Every other study treats the lens as a phase screen on one plane. Here the same lens is
also propagated through slice by slice (:func:`~kinoform_sim.optics.multislice.multislice`)
and the two foci are compared: at the design focal plane, at best focus, and as a
function of an error magnitude.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..optics import AngularSpectrum, lens_thickness
from .comparison import LensCase
from .runner import GridSpec, collect_metrics, focal_window, focus
from .sweep import METRICS, sweep_error
from .throughfocus import ThroughFocusScan, depth_of_focus, through_focus

__all__ = ["ModelComparison", "compare_models", "slice_convergence", "summary_rows", "print_summary",
           "run_thin_lens_check"]

_KEYS = ("eff", "I_max", "fwhm")


@dataclass
class ModelComparison:
    """One lens focused with the thin-lens and with the multislice model.

    thin, thick: through-focus scans (see :class:`~kinoform_sim.evaluation.throughfocus.ThroughFocusScan`);
                 planes are measured from the entrance plane of the lens in both
    thickness:   largest material thickness of the lens [m]
    slice_thickness, flat_side: settings of the multislice run
    """
    name: str
    thin: ThroughFocusScan
    thick: ThroughFocusScan
    thickness: float
    slice_thickness: float
    flat_side: str = "upstream"
    design: dict = field(default_factory=dict)


def compare_models(case: LensCase, grid: GridSpec, slice_thickness=1e-7, flat_side="upstream",
                   half_range_dof=1.5, num=31, widths=30, w0=None, verbose=True) -> ModelComparison:
    """Scan the focus of `case` with both lens models over f +/- `half_range_dof` depths of focus."""
    design = case.design
    z = design.f + np.linspace(-1, 1, int(num)) * half_range_dof * depth_of_focus(design)
    window = focal_window(design, grid, w0=w0, widths=widths)
    thickness = lens_thickness(design.build(grid.build(), errors=case.errors))

    thin = through_focus(case, grid, z, window, w0=w0, verbose=False)
    thick = through_focus(case, grid, z, window, w0=w0, verbose=False,
                          slice_thickness=slice_thickness, flat_side=flat_side)
    if verbose:
        print(f"  [{case.name}] thickness {thickness*1e6:.1f} um: efficiency at best focus "
              f"{thin.best['eff']:.4f} (thin) -> {thick.best['eff']:.4f} (multislice)")
    return ModelComparison(name=case.name, thin=thin, thick=thick, thickness=thickness,
                           slice_thickness=slice_thickness, flat_side=flat_side,
                           design={"f": design.f, "R": design.R, "energy": design.energy, "kind": design.name})


def slice_convergence(case: LensCase, grid: GridSpec, slice_thicknesses, flat_side="upstream", w0=None) -> list[dict]:
    """Focal-plane metrics of the multislice model for a series of slice thicknesses."""
    rows = []
    for dz in slice_thicknesses:
        simulation = grid.build()
        lens = case.design.build(simulation, errors=case.errors)
        wave, P_in = focus(lens, AngularSpectrum(simulation), case.design.energy, w0=w0,
                           slice_thickness=float(dz), flat_side=flat_side)
        metrics = collect_metrics(P_in, wave, lens, case.name)
        slices = max(1, int(np.ceil(lens_thickness(lens) / float(dz) - 1e-9)))
        rows.append({"slice_thickness": float(dz), "slices": slices,
                     **{key: float(metrics[key]) for key in _KEYS}})
    return rows


def summary_rows(comparisons) -> list[dict]:
    """One row per lens: both models at the design focal plane and at best focus."""
    rows = []
    for c in comparisons:
        row = {"case": c.name, "thickness": c.thickness}
        for label, scan in (("thin", c.thin), ("thick", c.thick)):
            row[f"focal_shift_{label}"] = scan.focal_shift
            for key in _KEYS:
                row[f"{key}_nominal_{label}"] = scan.nominal[key]
                row[f"{key}_best_{label}"] = scan.best[key]
        row["eff_ratio_nominal"] = c.thick.nominal["eff"] / c.thin.nominal["eff"]
        row["eff_ratio_best"] = c.thick.best["eff"] / c.thin.best["eff"]
        rows.append(row)
    return rows


def print_summary(comparisons):
    header = (f"{'Case':<26}{'T [um]':>8}{'eff at f thin/thick':>22}{'eff best thin/thick':>22}"
              f"{'ratio':>8}{'FWHM best [nm]':>18}{'shift [um]':>16}")
    print("=" * len(header)); print(header); print("-" * len(header))
    for r in summary_rows(comparisons):
        print(f"{r['case']:<26}{r['thickness']*1e6:>8.1f}"
              f"{r['eff_nominal_thin']:>13.4f} /{r['eff_nominal_thick']:>7.4f}"
              f"{r['eff_best_thin']:>13.4f} /{r['eff_best_thick']:>7.4f}"
              f"{r['eff_ratio_best']:>8.3f}"
              f"{r['fwhm_best_thin']*1e9:>10.1f} /{r['fwhm_best_thick']*1e9:>6.1f}"
              f"{r['focal_shift_thin']*1e6:>8.1f} /{r['focal_shift_thick']*1e6:>6.1f}")
    print("=" * len(header))


def _cut_at_best_focus(scan: ThroughFocusScan):
    """Stored intensity cut on the plane closest to best focus."""
    return scan.intensity[int(np.argmin(np.abs(scan.z - scan.best["z"])))]


def run_thin_lens_check(config: dict, outdir):
    """Run the comparison described by `config`; write the numbers and a figure to `outdir`.

    ``multislice:`` gives ``slice_thickness`` [m] and ``flat_side``; ``scan:`` the
    through-focus range (``half_range_dof``, ``num``, ``widths``); ``cases:`` the lenses,
    as in the through-focus study; ``convergence:`` a list of slice thicknesses tried on
    the first case; ``sweeps:`` error sweeps run with both models
    (``name``, ``error``, ``param``, ``start``/``stop``/``num`` or ``values``, ``error_kwargs``,
    and optionally lens fields under ``lens``). Each sweep is also run with the lens
    reversed, since a thick lens is not the same from both sides.
    """
    import json

    from ..config import (design_from_config, errors_from_config, grid_from_config, save_config,
                          values_from_config)
    from ..optics import get_error
    from ..plotting.thicklens import plot_thin_lens_check
    from .io import _plain

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    grid = grid_from_config(config)
    w0 = config["beam"].get("w0")
    settings = config.get("multislice", {})
    dz, flat_side = float(settings.get("slice_thickness", 1e-7)), settings.get("flat_side", "upstream")
    scan = config.get("scan", {})

    print(f"Thin-lens check: slices of {dz*1e9:.0f} nm, flat side {flat_side}")
    cases, comparisons = [], []
    for entry in config["cases"]:
        entry = dict(entry)
        name = entry.pop("name")
        errors = errors_from_config(entry.pop("errors", None))
        case = LensCase(name=name, design=design_from_config(config, entry), errors=errors)
        cases.append(case)
        comparisons.append(compare_models(case, grid, slice_thickness=dz, flat_side=flat_side,
                                          half_range_dof=scan.get("half_range_dof", 1.5),
                                          num=scan.get("num", 31), widths=scan.get("widths", 30), w0=w0))
    print_summary(comparisons)

    convergence = []
    if config.get("convergence"):
        convergence = slice_convergence(cases[0], grid, config["convergence"], flat_side=flat_side, w0=w0)
        print(f"Slice convergence for {cases[0].name}:")
        for row in convergence:
            print(f"  slice {row['slice_thickness']*1e9:>7.0f} nm ({row['slices']:>4} slices)  "
                  f"eff={row['eff']:.5f}  I_max={row['I_max']:.5g}  FWHM={row['fwhm']*1e9:.3f} nm")

    sweeps = []
    for entry in config.get("sweeps") or []:
        design = design_from_config(config, entry.get("lens"))
        values = values_from_config(entry)
        kwargs = dict(designs=design, grid=grid, error_model=get_error(entry["error"]), param=entry["param"],
                      err_values=values, error_kwargs=entry.get("error_kwargs"),
                      metrics=[METRICS["focal_efficiency"], METRICS["FWHM"]], w0=w0, verbose=False)
        print(f"Sweep {entry['name']} with both models ({len(values)} values)...")
        thin = sweep_error(**kwargs).series[0]
        thick = sweep_error(**kwargs, slice_thickness=dz, flat_side=flat_side).series[0]
        other_side = "downstream" if flat_side == "upstream" else "upstream"
        reversed_ = sweep_error(**kwargs, slice_thickness=dz, flat_side=other_side).series[0]
        sweeps.append({"name": entry["name"], "param": entry["param"], "values": values,
                       "xlabel": entry.get("xlabel", entry["param"]),
                       "x_scale_factor": float(entry.get("x_scale_factor", 1.0)),
                       "thin": thin.values, "thick": thick.values, "thick_reversed": reversed_.values,
                       "thin_reference": thin.reference, "thick_reference": thick.reference,
                       "thick_reversed_reference": reversed_.reference})
        for v, a, b, c in zip(values, thin.values["focal_efficiency"], thick.values["focal_efficiency"],
                              reversed_.values["focal_efficiency"]):
            print(f"  {entry['param']}={v:.3e}  eff thin={a:.4f}  multislice={b:.4f}  lens reversed={c:.4f}")

    with open(outdir / "thin_lens_check.json", "w") as file:
        json.dump(_plain({"slice_thickness": dz, "flat_side": flat_side, "cases": summary_rows(comparisons),
                          "convergence": convergence, "sweeps": sweeps}), file, indent=1)
    arrays = {}
    for c in comparisons:
        arrays[f"{c.name}/x"] = c.thin.x
        arrays[f"{c.name}/thin"], arrays[f"{c.name}/thick"] = _cut_at_best_focus(c.thin), _cut_at_best_focus(c.thick)
        arrays[f"{c.name}/z"] = c.thin.z
        arrays[f"{c.name}/I_max_thin"], arrays[f"{c.name}/I_max_thick"] = c.thin.curves["I_max"], c.thick.curves["I_max"]
    np.savez_compressed(outdir / "thin_lens_check.npz", **arrays)
    print(f"Saved thin-lens check data to {outdir / 'thin_lens_check'}.json/.npz")
    save_config(config, outdir / "config_used.yaml")

    plot_thin_lens_check(comparisons, convergence, sweeps, outdir / "thin_lens_check.png")
    return comparisons, convergence, sweeps

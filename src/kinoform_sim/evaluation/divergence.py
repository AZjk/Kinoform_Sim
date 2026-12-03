"""Divergent beams: a source at a finite distance, and a source of finite size.

Every other study sends a plane wave into the lens. A real beam diverges, in two
different senses that have different consequences:

- The source is at a finite distance p. The wavefront is curved but the beam is still
  coherent. The lens images the source to q = f p / (p - f) instead of f; the scan in
  :func:`source_distance_scan` checks where the focus goes and whether anything is lost
  once the sample is moved there.
- The source has a finite size, so the lens sees an incoherent set of plane waves over
  a range of angles. Each angle focuses to a different point, and the focus is blurred
  by the image of the source. :func:`angular_spread_sweep` adds up the foci of a
  Gaussian distribution of angles of rms width sigma.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..optics import AngularSpectrum
from .comparison import LensCase
from .runner import GridSpec, collect_metrics, focal_window, focus, image_distance
from .throughfocus import depth_of_focus, through_focus
from .tolerance import crossing

__all__ = ["angular_samples", "angular_spread_sweep", "source_distance_scan", "spread_tolerances",
           "run_beam_divergence"]

_KEYS = ("eff", "I_max", "fwhm")
_FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))


def angular_samples(sigma, wavelength, aperture, span=3.0, per_resolution=5):
    """Angles [rad] and weights of a Gaussian angular distribution of rms width `sigma`.

    The angles cover +/- `span` sigma. Neighbouring angles focus `per_resolution` times
    closer together than the diffraction-limited spot is wide (the spot subtends
    ``wavelength / aperture``), so that the summed focus is smooth.
    """
    if sigma <= 0:
        return np.zeros(1), np.ones(1)
    step = wavelength / aperture / per_resolution
    half = max(4, int(np.ceil(span * sigma / step)))
    angles = np.linspace(-span * sigma, span * sigma, 2 * half + 1)
    return angles, np.exp(-angles**2 / (2 * sigma**2))


def angular_spread_sweep(case: LensCase, grid: GridSpec, sigmas, w0=None, verbose=True) -> dict:
    """Focus of `case` at its design focal plane for beams of rms angular spread `sigmas` [rad].

    Returns ``{"sigma": ..., "samples": ..., "eff": ..., "I_max": ..., "fwhm": ...,
    "fwhm_quadrature": ...}``. The last entry is the usual estimate
    ``sqrt(fwhm_0^2 + (2.355 f sigma)^2)``, exact only for a Gaussian spot.
    """
    design = case.design
    sigmas = np.asarray(sigmas, dtype=float)
    result = {"sigma": sigmas, "samples": np.zeros(len(sigmas), dtype=int),
              **{key: np.zeros(len(sigmas)) for key in _KEYS}}
    for i, sigma in enumerate(sigmas):
        simulation = grid.build()
        lens = design.build(simulation, errors=case.errors)
        angles, weights = angular_samples(sigma, design.wavelength, 2 * lens.R)
        wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, w0=w0,
                           angles=angles, angle_weights=weights)
        metrics = collect_metrics(P_in, wave, lens, case.name, design.wavelength)
        result["samples"][i] = len(angles)
        for key in _KEYS:
            result[key][i] = metrics[key]
        if verbose:
            print(f"  [{case.name}] sigma={sigma*1e6:.3f} urad ({len(angles)} angles)  "
                  f"FWHM={metrics['fwhm']*1e9:.1f} nm  eff={metrics['eff']:.4f}")
    result["fwhm_quadrature"] = np.hypot(result["fwhm"][0], _FWHM_PER_SIGMA * design.f * sigmas)
    return result


def spread_tolerances(result: dict, efficiency_change=-0.10, fwhm_change=0.10) -> dict:
    """Angular spread at which the efficiency has dropped and the FWHM has grown by the given fractions."""
    eff, fwhm = result["eff"], result["fwhm"]
    tol_eff, status_eff = crossing(result["sigma"], eff, eff[0] * (1 + efficiency_change), rising=False)
    tol_fwhm, status_fwhm = crossing(result["sigma"], fwhm, fwhm[0] * (1 + fwhm_change), rising=True)
    return {"efficiency_tolerance": tol_eff, "efficiency_status": status_eff,
            "fwhm_tolerance": tol_fwhm, "fwhm_status": status_fwhm}


def source_distance_scan(case: LensCase, grid: GridSpec, distances, half_range_dof=1.5, num=31, widths=30,
                         w0=None, verbose=True) -> list[dict]:
    """Through-focus scan of `case` for point sources at `distances` [m] upstream (None or inf = plane wave).

    Each scan is centred on the thin-lens image distance q. A row holds the source
    distance, q, the best focus found, and the metrics at the design focal plane
    (``*_at_f``) and at best focus. ``I_max_scaled`` is the peak intensity at best focus
    times q/f: an aberration-free lens gives the plane-wave value, because the spot
    only grows in proportion to q.
    """
    design = case.design
    rows = []
    for distance in distances:
        p = None if distance is None or not np.isfinite(distance) else float(distance)
        q = image_distance(design.f, p)
        scale = q / design.f
        z = q + np.linspace(-1, 1, int(num)) * half_range_dof * depth_of_focus(design) * scale**2
        window = focal_window(design, grid, w0=w0, widths=widths * scale)
        scan = through_focus(case, grid, z, window, w0=w0, verbose=False, source_distance=p)
        row = {"lens": case.name, "source_distance": np.inf if p is None else p, "image_distance": q,
               "best_focus": scan.best["z"], "focal_shift": scan.focal_shift, "expected_shift": q - design.f,
               **{f"{key}_at_f": scan.nominal[key] for key in _KEYS},
               **{f"{key}_best": scan.best[key] for key in _KEYS},
               "I_max_scaled": scan.best["I_max"] * scale}
        rows.append(row)
        if verbose:
            print(f"  [{case.name}] p={row['source_distance']:.4g} m: focus at f{scan.focal_shift*1e6:+.1f} um "
                  f"(expected {(q-design.f)*1e6:+.1f}), FWHM {scan.best['fwhm']*1e9:.1f} nm, "
                  f"eff {scan.best['eff']:.4f} (at f: {scan.nominal['eff']:.4f})")
    return rows


def run_beam_divergence(config: dict, outdir):
    """Run the divergence study described by `config`; write the numbers and a figure to `outdir`.

    ``cases:`` lists the lenses as in the through-focus study. ``angular_spread:`` gives
    the rms angular widths [rad] (``start``/``stop``/``num`` or ``values``; a case may
    override it under ``angular_spread``). ``source_distance:`` gives ``values`` [m] and
    the through-focus settings ``half_range_dof``, ``num`` and ``widths``; a case may
    list its own ``source_distances``.
    """
    import json

    from ..config import design_from_config, errors_from_config, grid_from_config, save_config, values_from_config
    from ..plotting.divergence import plot_beam_divergence
    from .io import _plain

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    grid = grid_from_config(config)
    w0 = config["beam"].get("w0")
    distance_cfg = config.get("source_distance", {})

    results = []
    for entry in config["cases"]:
        entry = dict(entry)
        name = entry.pop("name")
        errors = errors_from_config(entry.pop("errors", None))
        sigmas = values_from_config({**config["angular_spread"], **(entry.pop("angular_spread", None) or {})})
        distances = entry.pop("source_distances", distance_cfg.get("values", []))
        case = LensCase(name=name, design=design_from_config(config, entry), errors=errors)
        design = case.design

        print(f"Angular spread, {name}: {len(sigmas)} widths up to {sigmas.max()*1e6:.3g} urad")
        spread = angular_spread_sweep(case, grid, sigmas, w0=w0)
        tolerance = spread_tolerances(spread)
        print(f"Source distance, {name}: {list(distances)} m")
        rows = source_distance_scan(case, grid, [None, *distances],
                                    half_range_dof=distance_cfg.get("half_range_dof", 1.5),
                                    num=distance_cfg.get("num", 31), widths=distance_cfg.get("widths", 30), w0=w0)
        results.append({"name": name,
                        "design": {"f": design.f, "R": design.R, "energy": design.energy, "kind": design.name,
                                   "wavelength": design.wavelength},
                        "angular_spread": spread, "tolerances": tolerance, "source_distance": rows})

    header = f"{'Lens':<24}{'FWHM +10% [urad]':>18}{'eff -10% [urad]':>17}{'in units of lambda/D':>24}"
    print("=" * len(header)); print(header); print("-" * len(header))
    for r in results:
        t, unit = r["tolerances"], r["design"]["wavelength"] / (2 * r["design"]["R"])
        mark = lambda value, status: f"{'>' if status == 'beyond' else ''}{value*1e6:.3f}"
        print(f"{r['name']:<24}{mark(t['fwhm_tolerance'], t['fwhm_status']):>18}"
              f"{mark(t['efficiency_tolerance'], t['efficiency_status']):>17}"
              f"{t['fwhm_tolerance']/unit:>12.3f} /{t['efficiency_tolerance']/unit:>7.3f}")
    print("=" * len(header))

    with open(outdir / "beam_divergence.json", "w") as file:
        json.dump(_plain(results), file, indent=1)
    print(f"Saved divergence data to {outdir / 'beam_divergence.json'}")
    save_config(config, outdir / "config_used.yaml")
    plot_beam_divergence(results, outdir / "beam_divergence.png")
    return results

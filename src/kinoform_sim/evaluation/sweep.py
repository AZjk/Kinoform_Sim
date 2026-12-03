"""Sweep the magnitude of one fabrication error and record how the focus degrades."""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..optics import AngularSpectrum, LensDesign, multislice
from .metrics import (FWHM, focal_efficiency, max_intensity, mean_intensity, strehl_ratio, total_power)
from .runner import GridSpec, airy_radius, make_beam

__all__ = ["METRICS", "SweepSeries", "SweepResult", "sweep_error", "run_sweep"]

#: name -> metric, for selecting metrics from a config file
METRICS = {
    "focal_efficiency": focal_efficiency,
    "FWHM": FWHM,
    "strehl_ratio": strehl_ratio,
    "max_intensity": max_intensity,
    "mean_intensity": mean_intensity,
    "total_power": total_power,
}


def _bind_metric(metric_func, *, ref_source, P_in, radius):
    '''Wrap a metric so it can be called as `metric(wave)`.'''
    name = metric_func.__name__
    if name == "strehl_ratio":
        return functools.partial(strehl_ratio, ref_source)
    if name == "focal_efficiency":
        return functools.partial(focal_efficiency, P_in, radius=radius)
    return metric_func


def _safe_call(f, wave):
    try:
        return f(wave)
    except Exception:
        return np.nan


def _nanmean(values):
    values = np.asarray(values, dtype=float)
    return np.nan if np.all(np.isnan(values)) else float(np.nanmean(values))


def _nanstd(samples):
    """Standard deviation over seeds (axis 0), ignoring failed runs; nan where every run failed."""
    samples = np.asarray(samples, dtype=float)
    out = np.full(samples.shape[1], np.nan)
    ok = ~np.all(np.isnan(samples), axis=0)
    out[ok] = np.nanstd(samples[:, ok], axis=0)
    return out


@dataclass
class SweepSeries:
    """One curve of a sweep: a lens design illuminated at one energy.

    values:    metric name -> array with one entry per swept error value
               (the mean over seeds when the sweep was repeated over seeds)
    reference: metric name -> value for the error-free lens at the same energy
    profiles:  focal-plane intensity cuts kept for plotting (see `sweep_error`), or None
    spread:    metric name -> standard deviation over seeds, or None
    samples:   metric name -> array of shape (n_seeds, n_values), or None
    """
    design: str
    energy: float
    values: dict
    reference: dict
    profiles: dict | None = None
    spread: dict | None = None
    samples: dict | None = None


@dataclass
class SweepResult:
    """Outcome of :func:`sweep_error`."""
    name: str
    error: str
    param: str
    err_values: np.ndarray
    metrics: list
    series: list = field(default_factory=list)
    error_kwargs: dict = field(default_factory=dict)
    seeds: list | None = None

    def by_design(self, design, energy=None) -> SweepSeries:
        for s in self.series:
            if s.design == design and (energy is None or s.energy == energy):
                return s
        raise KeyError(design)


def _focus(design: LensDesign, grid: GridSpec, energy, w0, dispersive, error=None, slice_thickness=None,
           flat_side="upstream"):
    """One run of the sweep: ideal lens, incident power, then the error, then the focus."""
    simulation = grid.build()
    source = make_beam(simulation, energy, w0=w0)
    lens = design.build(simulation)
    if dispersive:
        lens.init_refractive_index(source)

    # incident power is taken through the designed aperture, before the error reshapes the lens
    source.filter(lens)
    P_in = total_power(source)

    if error is not None:
        error_model, kwargs = error
        lens.add_error(error_model, **kwargs)
    if slice_thickness is None:
        lens.transform(source)
        source.propagate(lens.f, AngularSpectrum(simulation))
    else:
        # thick-lens model: the focal plane stays a distance f behind the entrance plane
        travelled = multislice(lens, source, slice_thickness=slice_thickness, flat_side=flat_side)
        source.propagate(lens.f - travelled, AngularSpectrum(simulation))
    return source, lens, P_in


def sweep_error(designs, grid: GridSpec, error_model, param, err_values, error_kwargs=None,
                metrics=(focal_efficiency, FWHM), energies=None, w0=None, dispersive=False,
                seeds=None, keep_profiles=0, name=None, verbose=True, slice_thickness=None,
                flat_side="upstream") -> SweepResult:
    '''
    Sweep an error magnitude (etch depth, taper width, height proportion, ...) and
    record focal-plane metrics for every lens design and illumination energy.

    args
    - designs:      a LensDesign or a list of them
    - grid:         simulation box; every run gets a fresh one
    - error_model:  an error model from kinoform_sim.optics.errors (e.g. random_etch)
    - param:        name of the keyword of `error_model` that takes `err_values`
    - err_values:   iterable of magnitudes to sweep over
    - error_kwargs: extra keywords forwarded to `error_model` (e.g. {"interval": 3, "seed": 0})
    - metrics:      metric callables, each called as `metric(wave)`; strehl_ratio and
                    focal_efficiency are bound to the per-run reference wave / incident
                    power / Airy radius.
    - energies:     illumination energies [eV]; default is each design's own energy.
                    The lens is always shaped for its design energy.
    - dispersive:   use the refractive index at the illumination energy instead of the
                    design energy. Only matters for off-design `energies`.
    - seeds:        for random error models: repeat every error value once per seed and
                    record the mean, the standard deviation and the individual samples.
                    An integer n means seeds 0..n-1. Each seed is passed to the model as
                    its `seed` argument.
    - slice_thickness: carry the wave through the full thickness of the lens in slices of
                    this size [m] instead of using the thin-lens model (see
                    kinoform_sim.optics.multislice). Slower by the number of slices.
                    `flat_side` says which side of the lens faces the beam.
    - keep_profiles: keep the focal intensity cut for this many evenly spaced error
                    values (plus the error-free reference), for slice plots. 1-D only.
                    With seeds, the cuts are those of the first seed.

    Each series also holds the metrics of the ideal (error-free) lens at the same
    energy, which defines Strehl = 1.
    '''
    designs = [designs] if isinstance(designs, LensDesign) else list(designs)
    error_kwargs = dict(error_kwargs or {})
    err_values = np.asarray(list(err_values), dtype=float)
    metric_names = [m.__name__ for m in metrics]
    say = print if verbose else (lambda *a, **k: None)

    if seeds is not None:
        seeds = list(range(seeds)) if isinstance(seeds, (int, np.integer)) else [int(s) for s in seeds]
        if not seeds:
            raise ValueError("seeds must name at least one seed")
        error_kwargs.pop("seed", None)  # the swept seeds replace a fixed one

    kept = set()
    if keep_profiles:
        if grid.dim != 1:
            raise ValueError("keep_profiles is only available for 1-D sweeps")
        kept = set(np.unique(np.round(np.linspace(0, len(err_values) - 1, keep_profiles)).astype(int)).tolist())

    result = SweepResult(name=name or error_model.__name__, error=error_model.__name__, param=param,
                         err_values=err_values, metrics=metric_names, error_kwargs=error_kwargs,
                         seeds=seeds)

    for design in designs:
        for E in ([design.energy] if energies is None else energies):
            say("=" * 50)
            say(f"design={design.name}  E [eV]:", E)
            out = {m: np.zeros(len(err_values)) for m in metric_names}

            # Per-energy ideal reference: design-wavelength lens, no errors,
            # illuminated at E. Defines Strehl=1 at err=0.
            ref_source, ref_lens, ref_P_in = _focus(design, grid, E, w0, dispersive, slice_thickness=slice_thickness,
                                                         flat_side=flat_side)
            ref_radius = airy_radius(ref_source.wavelength, ref_lens)
            ref_vals = {}
            for m, m_name in zip(metrics, metric_names):
                bound = _bind_metric(m, ref_source=ref_source, P_in=ref_P_in, radius=ref_radius)
                ref_vals[m_name] = _safe_call(bound, ref_source)
            say("ref:", "  ".join(f"{k}={v:.3e}" for k, v in ref_vals.items()))

            profiles = None
            if kept:
                profiles = {"x": np.asarray(ref_source.grid), "reference": np.asarray(ref_source.intensity()),
                            "indices": sorted(kept), "intensity": []}

            samples = None if seeds is None else {m: np.zeros((len(seeds), len(err_values))) for m in metric_names}

            for i, e in enumerate(err_values):
                for k, seed in enumerate([None] if seeds is None else seeds):
                    kwargs = {param: float(e), **error_kwargs}
                    if seed is not None:
                        kwargs["seed"] = seed
                    source, lens, P_in = _focus(design, grid, E, w0, dispersive, error=(error_model, kwargs),
                                                 slice_thickness=slice_thickness, flat_side=flat_side)
                    radius = airy_radius(source.wavelength, lens)
                    for m, m_name in zip(metrics, metric_names):
                        bound = _bind_metric(m, ref_source=ref_source, P_in=P_in, radius=radius)
                        value = _safe_call(bound, source)
                        if samples is None:
                            out[m_name][i] = value
                        else:
                            samples[m_name][k, i] = value
                    if i in kept and k == 0:
                        profiles["intensity"].append(np.asarray(source.intensity()))

                if samples is not None:
                    for m_name in metric_names:
                        out[m_name][i] = _nanmean(samples[m_name][:, i])

                say(f"[{i+1}/{len(err_values)}] {param}={e:.3e}  "
                    + "  ".join(f"{k}={out[k][i]:.3e}" for k in out)
                    + (f"  (mean of {len(seeds)} seeds)" if seeds else ""))

            if profiles is not None:
                profiles["intensity"] = np.array(profiles["intensity"])
            spread = None if samples is None else {m: _nanstd(samples[m]) for m in metric_names}
            result.series.append(SweepSeries(design=design.name, energy=float(E), values=out,
                                             reference=ref_vals, profiles=profiles,
                                             spread=spread, samples=samples))
    return result


def run_sweep(config: dict, outdir) -> SweepResult:
    """Run the error sweep described by `config`; write the numbers and figures to `outdir`.

    Reads ``error``, ``sweep``, ``error_kwargs``, ``designs``, ``metrics``, ``energies``,
    ``dispersive``, ``seeds``, ``slice_thickness`` and ``plot`` from the config (see
    ``studies/README.md``).
    """
    from ..config import (design_from_config, grid_from_config, save_config, values_from_config)
    from ..optics import get_error
    from ..plotting.sweeps import plot_sweep_figures
    from .io import save_sweep

    outdir = Path(outdir)
    grid = grid_from_config(config)
    plot = config.get("plot", {})
    designs = [design_from_config(config, lens) for lens in config.get("designs") or [None]]

    result = sweep_error(
        designs, grid, get_error(config["error"]), config["sweep"]["param"],
        values_from_config(config["sweep"]),
        error_kwargs=config.get("error_kwargs"),
        metrics=[METRICS[m] for m in config.get("metrics", ["focal_efficiency", "FWHM"])],
        energies=config.get("energies"), w0=config["beam"].get("w0"),
        dispersive=config.get("dispersive", False), seeds=config.get("seeds"),
        keep_profiles=plot.get("slices", 0), name=config.get("name"),
        slice_thickness=config.get("slice_thickness"), flat_side=config.get("flat_side", "upstream"),
    )

    save_sweep(result, outdir)
    save_config(config, outdir / "config_used.yaml")
    plot_sweep_figures(result, config, designs, grid, outdir)
    return result

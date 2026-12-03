"""Save and load study results, so figures can be redrawn without re-running a simulation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["save_sweep", "load_sweep", "save_comparison", "load_comparison",
           "save_through_focus", "load_through_focus"]


def _plain(value):
    """Make numpy scalars and arrays JSON-serialisable."""
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None  # nan
    return value


def save_sweep(result, outdir, stem="sweep"):
    """Write a :class:`~kinoform_sim.evaluation.sweep.SweepResult` as ``<stem>.json`` + ``<stem>.npz``.

    The JSON file holds everything but the kept intensity profiles and is readable by
    eye; the npz file holds the arrays.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    meta = {
        "name": result.name, "error": result.error, "param": result.param,
        "error_kwargs": result.error_kwargs, "metrics": result.metrics,
        "err_values": result.err_values, "seeds": result.seeds,
        "series": [{"design": s.design, "energy": s.energy, "reference": s.reference, "values": s.values,
                    "spread": s.spread}
                   for s in result.series],
    }
    with open(outdir / f"{stem}.json", "w") as file:
        json.dump(_plain(meta), file, indent=1)

    arrays = {"err_values": result.err_values}
    for i, s in enumerate(result.series):
        for metric, values in s.values.items():
            arrays[f"series{i}/{metric}"] = values
        for metric, values in (s.samples or {}).items():
            arrays[f"series{i}/samples/{metric}"] = values
        if s.profiles is not None:
            for key, values in s.profiles.items():
                arrays[f"series{i}/profiles/{key}"] = np.asarray(values)
    np.savez_compressed(outdir / f"{stem}.npz", **arrays)
    print(f"Saved sweep data to {outdir / stem}.json/.npz")


def load_sweep(outdir, stem="sweep"):
    """Read back what :func:`save_sweep` wrote."""
    from .sweep import SweepResult, SweepSeries

    outdir = Path(outdir)
    with open(outdir / f"{stem}.json") as file:
        meta = json.load(file)
    arrays = np.load(outdir / f"{stem}.npz")

    series = []
    for i, s in enumerate(meta["series"]):
        prefix = f"series{i}/profiles/"
        profiles = {key[len(prefix):]: arrays[key] for key in arrays.files if key.startswith(prefix)}
        if profiles:
            profiles["indices"] = profiles["indices"].tolist()
        seeded = f"series{i}/samples/{meta['metrics'][0]}" in arrays.files
        samples = {m: arrays[f"series{i}/samples/{m}"] for m in meta["metrics"]} if seeded else None
        spread = {m: np.array(v, dtype=float) for m, v in s["spread"].items()} if s.get("spread") else None
        series.append(SweepSeries(design=s["design"], energy=s["energy"],
                                  values={m: arrays[f"series{i}/{m}"] for m in meta["metrics"]},
                                  reference={m: np.nan if v is None else v for m, v in s["reference"].items()},
                                  profiles=profiles or None, spread=spread, samples=samples))
    return SweepResult(name=meta["name"], error=meta["error"], param=meta["param"],
                       err_values=arrays["err_values"], metrics=meta["metrics"], series=series,
                       error_kwargs=meta["error_kwargs"], seeds=meta.get("seeds"))


def _central_cut(wave):
    """Central line cut of the focal intensity and its coordinate [m]."""
    I = np.asarray(wave.intensity())
    if wave.dim == 1:
        return np.asarray(wave.grid) * wave.Rx, I
    X, _ = wave.grid
    row = I.shape[0] // 2
    return np.asarray(X[row, :]) * wave.Rx, I[row, :]


def save_comparison(result, outdir, stem="comparison"):
    """Write a :class:`~kinoform_sim.evaluation.comparison.ComparisonResult`.

    ``<stem>.json`` holds the metrics of every case and the focal window;
    ``<stem>.npz`` holds the central cut of each focal intensity as ``<name>/x`` and
    ``<name>/I``.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    window = result.window
    meta = {"metrics": result.metrics,
            "window": {"Rx": window.Rx, "Ry": window.Ry, "Lx": window.Lx, "Ly": window.Ly,
                       "reference": window.reference}}
    with open(outdir / f"{stem}.json", "w") as file:
        json.dump(_plain(meta), file, indent=1)

    arrays = {}
    for name, (wave, _, _) in result.entries.items():
        arrays[f"{name}/x"], arrays[f"{name}/I"] = _central_cut(wave)
    np.savez_compressed(outdir / f"{stem}.npz", **arrays)
    print(f"Saved comparison data to {outdir / stem}.json/.npz")


def load_comparison(outdir, stem="comparison"):
    """Read back what :func:`save_comparison` wrote, as ``(meta, cuts)`` with ``cuts[name] = (x, I)``."""
    outdir = Path(outdir)
    with open(outdir / f"{stem}.json") as file:
        meta = json.load(file)
    arrays = np.load(outdir / f"{stem}.npz")
    names = sorted({key.rsplit("/", 1)[0] for key in arrays.files})
    return meta, {name: (arrays[f"{name}/x"], arrays[f"{name}/I"]) for name in names}


def save_through_focus(scans, outdir, stem="through_focus"):
    """Write a list of :class:`~kinoform_sim.evaluation.throughfocus.ThroughFocusScan`.

    ``<stem>.json`` holds the summary of every case (focal shift, depth of focus,
    metrics at the design focal plane and at best focus); ``<stem>.npz`` holds the
    curves and intensity maps as ``<name>/z``, ``<name>/<metric>``, ``<name>/x`` and
    ``<name>/intensity``.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    meta = [{"name": s.name, "f": s.f, "focal_shift": s.focal_shift, "depth_of_focus": s.depth_of_focus,
             "nominal": s.nominal, "best": s.best} for s in scans]
    with open(outdir / f"{stem}.json", "w") as file:
        json.dump(_plain(meta), file, indent=1)

    arrays = {}
    for s in scans:
        arrays[f"{s.name}/z"], arrays[f"{s.name}/x"], arrays[f"{s.name}/intensity"] = s.z, s.x, s.intensity
        for metric, values in s.curves.items():
            arrays[f"{s.name}/{metric}"] = values
    np.savez_compressed(outdir / f"{stem}.npz", **arrays)
    print(f"Saved through-focus data to {outdir / stem}.json/.npz")


def load_through_focus(outdir, stem="through_focus"):
    """Read back what :func:`save_through_focus` wrote."""
    from .throughfocus import ThroughFocusScan

    outdir = Path(outdir)
    with open(outdir / f"{stem}.json") as file:
        meta = json.load(file)
    arrays = np.load(outdir / f"{stem}.npz")

    def _nan(value):
        return np.nan if value is None else value

    scans = []
    for m in meta:
        name = m["name"]
        curves = {key[len(name) + 1:]: arrays[key] for key in arrays.files
                  if key.startswith(f"{name}/") and key.rsplit("/", 1)[1] not in ("z", "x", "intensity")}
        scans.append(ThroughFocusScan(
            name=name, z=arrays[f"{name}/z"], f=m["f"], curves=curves, x=arrays[f"{name}/x"],
            intensity=arrays[f"{name}/intensity"],
            nominal={k: _nan(v) for k, v in m["nominal"].items()},
            best={k: _nan(v) for k, v in m["best"].items()},
            focal_shift=_nan(m["focal_shift"]), depth_of_focus=_nan(m["depth_of_focus"])))
    return scans

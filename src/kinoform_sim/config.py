"""Study configuration: a YAML file per study, layered on a shared baseline.

A study config only states what differs from the baseline (``studies/baseline.yaml``):

    name: Sidewall Taper
    error: kinoform_sidewall_taper
    sweep: {param: err, start: 0, stop: 1.0e-7, num: 50}

:func:`load_config` merges the two; the ``*_from_config`` helpers turn the merged
dictionary into the objects the evaluation functions take.
"""
from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path

import numpy as np
import yaml

from . import backend
from .evaluation.runner import GridSpec
from .optics import LensDesign, get_error

__all__ = ["DEFAULTS", "load_config", "save_config", "grid_from_config", "design_from_config",
           "errors_from_config", "values_from_config", "load_study"]

#: used for anything neither the study config nor a baseline file provides
DEFAULTS = {
    "beam": {"energy": 8000.0, "w0": None},
    "lens": {"type": "kinoform", "f": 0.1, "R": 1.0e-4, "material": "Si", "density": 2.329},
    "grid": {"Lx": 3.0e-4, "Lz": 10000, "N": 100000, "dim": 1, "precision": "double"},
}

_LENS_FIELDS = ("type", "f", "R", "material", "density")
_LENS_OPTIONS = ("zone_height", "full", "p", "positive")


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-4`` (no decimal point) as a float."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)[eE][-+]?\d+$"),
    list("-+0123456789."),
)


def _read(path):
    with open(path, "r") as file:
        return yaml.load(file, Loader=_Loader) or {}


def _merge(base, override):
    """Recursively merge `override` into a copy of `base`; dictionaries merge, everything else replaces."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _find_baseline(config_path: Path):
    for folder in (config_path.parent, config_path.parent.parent):
        candidate = folder / "baseline.yaml"
        if candidate.is_file() and candidate.resolve() != config_path.resolve():
            return candidate
    return None


def load_config(path, baseline=None, overrides=None) -> dict:
    """Read a study config and fill in everything it leaves out.

    Layers, later ones winning: built-in :data:`DEFAULTS`, the baseline file, the study
    config, then `overrides`. The baseline is `baseline` if given, else the ``baseline:``
    key of the config (relative to it), else a ``baseline.yaml`` next to the config or
    one folder up.
    """
    path = Path(path)
    config = _read(path)

    if baseline is None and "baseline" in config:
        baseline = (path.parent / config["baseline"]).resolve()
    if baseline is None:
        baseline = _find_baseline(path)

    merged = copy.deepcopy(DEFAULTS)
    if baseline is not None:
        merged = _merge(merged, _read(baseline))
    merged = _merge(merged, {key: value for key, value in config.items() if key != "baseline"})
    if overrides:
        merged = _merge(merged, overrides)
    return merged


def save_config(config: dict, path):
    """Write `config` as YAML, e.g. next to the results it produced."""
    with open(path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def grid_from_config(config: dict) -> GridSpec:
    grid = config["grid"]
    return GridSpec(Lx=float(grid["Lx"]), Lz=float(grid["Lz"]), N=int(grid["N"]),
                    dim=int(grid.get("dim", 1)), precision=grid.get("precision", "double"))


def design_from_config(config: dict, lens: dict | None = None) -> LensDesign:
    """The baseline lens of `config`, with the fields in `lens` (if any) replacing its own."""
    spec = dict(config["lens"])
    if lens:
        if lens.get("type", spec["type"]) != spec["type"]:
            # options of another lens type do not carry over
            spec = {key: value for key, value in spec.items() if key in _LENS_FIELDS}
        spec.update(lens)

    options = {key: spec[key] for key in _LENS_OPTIONS if spec.get(key) is not None}
    label = spec.get("label", spec.get("name"))
    return LensDesign(kind=spec["type"], f=float(spec["f"]), R=float(spec["R"]),
                      energy=float(config["beam"]["energy"]), material=spec["material"],
                      density=float(spec["density"]), options=options, label=label)


def errors_from_config(entries) -> list:
    """``[{model: random_etch, max_err: 5e-9}, ...]`` -> ``[(random_etch, {"max_err": 5e-9}), ...]``."""
    errors = []
    for entry in entries or []:
        kwargs = dict(entry)
        errors.append((get_error(kwargs.pop("model")), kwargs))
    return errors


def values_from_config(sweep: dict) -> np.ndarray:
    """Sweep values, either listed (``values``) or as ``start``/``stop``/``num`` with ``scale: linear|log``."""
    if "values" in sweep:
        return np.asarray(sweep["values"], dtype=float)
    start, stop, num = float(sweep["start"]), float(sweep["stop"]), int(sweep["num"])
    if sweep.get("scale", "linear") == "log":
        return np.logspace(np.log10(start), np.log10(stop), num)
    return np.linspace(start, stop, num)


def load_study(folder, description=None, argv=None):
    """Command line shared by the study scripts; returns ``(config, outdir)``.

    `folder` is the study folder, which holds ``config.yaml`` and receives ``results/``.
    The grid can be changed from the command line without editing the config, e.g.
    ``python run.py -N 20000`` for a quick look.
    """
    folder = Path(folder)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=folder / "config.yaml",
                        help="study config (default: config.yaml in the study folder)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="baseline config (default: the nearest baseline.yaml)")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="where results go (default: results/ in the study folder)")
    parser.add_argument("-N", type=int, default=None, help="grid points per transverse axis")
    parser.add_argument("--dim", type=int, choices=[1, 2], default=None, help="simulation dimensionality")
    parser.add_argument("--precision", choices=["single", "double"], default=None)
    parser.add_argument("--backend", choices=list(backend.BACKENDS), default=None,
                        help="where propagation runs: numpy (CPU, default) or cupy (CUDA GPU)")
    parser.add_argument("--device", type=int, default=None, help="CUDA device index for --backend cupy")
    args = parser.parse_args(argv)

    if args.backend is not None or args.device is not None:
        backend.set_backend(args.backend or "cupy", args.device)
    if backend.gpu_enabled():
        print(f"Backend: {backend.describe()}")

    grid = {key: value for key, value in (("N", args.N), ("dim", args.dim), ("precision", args.precision))
            if value is not None}
    config = load_config(args.config, baseline=args.baseline, overrides={"grid": grid} if grid else None)

    outdir = args.outdir
    if outdir is None:
        # a non-default config gets its own subfolder so runs do not overwrite each other
        outdir = folder / "results"
        if args.config.resolve() != (folder / "config.yaml").resolve():
            outdir = outdir / args.config.stem
    outdir.mkdir(parents=True, exist_ok=True)
    return config, outdir

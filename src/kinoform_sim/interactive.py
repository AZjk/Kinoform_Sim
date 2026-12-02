"""Interactive setup: answer a few prompts and get a baseline config for the studies.

    python -m kinoform_sim.interactive studies/my_baseline.yaml
    python studies/random_etch/run.py --baseline studies/my_baseline.yaml

Pressing Enter keeps the value shown in brackets, which comes from `--start` (an
existing baseline to edit) or the built-in defaults. The answers are checked by
building the beam and the lens once before anything is written.
"""
import argparse
from pathlib import Path

from .config import DEFAULTS, design_from_config, grid_from_config, load_config, save_config
from .evaluation.runner import make_beam
from .optics import LENS_TYPES

BAR = "#" * 60
RULE = "-" * 60

parser = argparse.ArgumentParser(prog="python -m kinoform_sim.interactive", description=__doc__.splitlines()[0])
parser.add_argument("output", type=Path, help="baseline YAML file to write")
parser.add_argument("--start", type=Path, default=None, help="existing baseline to start from")


def _prompt(label: str, cast, default):
    raw = input(f"  > {label} [{default}]: ").strip()
    return default if raw == "" else cast(raw)


def _optional_float(text):
    return None if text.lower() in ("none", "null") else float(text)


def _bool(text):
    return text.lower() in ("1", "true", "t", "yes", "y")


def ask_beam(saved: dict) -> dict:
    print(BAR, "  Source Setup", BAR, sep="\n")
    beam = {"energy": _prompt("Energy [eV]", float, saved.get("energy")),
            "w0": _prompt("Gaussian beam waist w0 [m] (none = plane wave)", _optional_float, saved.get("w0"))}
    print(RULE)
    return beam


def ask_lens(saved: dict) -> dict:
    print(BAR, "  Lens Setup", BAR, sep="\n")
    print(f"  Available types: {', '.join(LENS_TYPES)}")
    kind = _prompt("Lens type", str.lower, saved.get("type"))
    if kind not in LENS_TYPES:
        raise ValueError(f"Unknown lens type: {kind!r}")

    lens = {"type": kind,
            "f": _prompt("Focal length f [m]", float, saved.get("f")),
            "R": _prompt("Aperture radius R [m]", float, saved.get("R")),
            "material": _prompt("Lens material (chemical formula)", str, saved.get("material")),
            "density": _prompt("Material density [g/cm^3]", float, saved.get("density"))}

    if kind in ("kinoform", "fzp"):
        default_height = "lambda/delta" if kind == "kinoform" else "lambda/(p*delta)"
        lens["zone_height"] = _prompt(f"Zone height [m] (none = {default_height})", _optional_float,
                                      saved.get("zone_height"))
        lens["full"] = _prompt("Full zones? (True/False)", _bool, saved.get("full", True))
    if kind == "fzp":
        lens["p"] = _prompt("Diffraction order p", int, saved.get("p", 2))
    print(RULE)
    return lens


def ask_grid(saved: dict) -> dict:
    print(BAR, "  Grid Setup", BAR, sep="\n")
    grid = {"Lx": _prompt("Transverse box width Lx [m]", float, saved.get("Lx")),
            "Lz": _prompt("Box length Lz [m]", float, saved.get("Lz")),
            "N": _prompt("Grid points per transverse axis", int, saved.get("N")),
            "dim": _prompt("Dimensionality (1 or 2)", int, saved.get("dim")),
            "precision": _prompt("Precision (single/double)", str.lower, saved.get("precision"))}
    print(RULE)
    return grid


def main():
    args = parser.parse_args()
    saved = load_config(args.start, baseline=args.start) if args.start else DEFAULTS

    config = {"beam": ask_beam(saved["beam"]), "lens": ask_lens(saved["lens"]), "grid": ask_grid(saved["grid"])}

    # build everything once so that a bad answer fails here, not in the middle of a study
    simulation = grid_from_config(config).build()
    make_beam(simulation, config["beam"]["energy"], w0=config["beam"]["w0"])
    lens = design_from_config(config).build(simulation)
    print(f"  {lens}")

    save_config(config, args.output)
    print(f"  Wrote {args.output}. Use it with:  python studies/<study>/run.py --baseline {args.output}")


if __name__ == "__main__":
    main()

"""Residual floor.

Focal efficiency and FWHM when etched valleys keep a floor of material.

    python studies/cap_floor/run.py               # the sweep in config.yaml
    python studies/cap_floor/run.py -N 20000      # quick look on a coarser grid
    python studies/cap_floor/run.py --config studies/cap_floor/other.yaml

Numbers go to results/sweep.json and sweep.npz, figures next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.sweep import run_sweep

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_sweep(config, outdir)

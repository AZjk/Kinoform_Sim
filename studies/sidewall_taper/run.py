"""Kinoform sidewall taper.

Focal efficiency and FWHM against the width of the taper on each zone's vertical wall.

    python studies/sidewall_taper/run.py               # the sweep in config.yaml
    python studies/sidewall_taper/run.py -N 20000      # quick look on a coarser grid
    python studies/sidewall_taper/run.py --config studies/sidewall_taper/other.yaml

Numbers go to results/sweep.json and sweep.npz, figures next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.sweep import run_sweep

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_sweep(config, outdir)

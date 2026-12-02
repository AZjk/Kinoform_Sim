"""Periodic etch roughness.

Focal efficiency and FWHM against the depth of a periodic height perturbation.

    python studies/periodic_etch/run.py               # the sweep in config.yaml
    python studies/periodic_etch/run.py -N 20000      # quick look on a coarser grid
    python studies/periodic_etch/run.py --config studies/periodic_etch/other.yaml

Numbers go to results/sweep.json and sweep.npz, figures next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.sweep import run_sweep

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_sweep(config, outdir)

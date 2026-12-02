"""Kinoform height shrink.

Focal efficiency and FWHM against the fraction of the design height the zones reach.

    python studies/height_shrink/run.py               # the sweep in config.yaml
    python studies/height_shrink/run.py -N 20000      # quick look on a coarser grid
    python studies/height_shrink/run.py --config studies/height_shrink/other.yaml

Numbers go to results/sweep.json and sweep.npz, figures next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.sweep import run_sweep

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_sweep(config, outdir)

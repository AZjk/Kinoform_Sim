"""Resolution-limited zone warping.

Focal efficiency and FWHM against the writing beam width that collapses thin outer zones.

    python studies/zone_warping/run.py               # the sweep in config.yaml
    python studies/zone_warping/run.py -N 20000      # quick look on a coarser grid
    python studies/zone_warping/run.py --config studies/zone_warping/other.yaml

Numbers go to results/sweep.json and sweep.npz, figures next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.sweep import run_sweep

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_sweep(config, outdir)

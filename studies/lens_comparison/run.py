"""Lens comparison: focus the same beam through several lenses.

    python studies/lens_comparison/run.py
    python studies/lens_comparison/run.py --dim 2 -N 2048
    python studies/lens_comparison/run.py --config studies/lens_comparison/config_manufactured.yaml

The lenses are listed under `lenses:` in the config. Metrics go to
results/comparison.json, focal cuts to comparison.npz, and the figure next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.comparison import run_lens_comparison

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_lens_comparison(config, outdir)

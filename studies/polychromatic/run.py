"""Polychromatic beam: one lens under a monochromatic and a polychromatic beam.

    python studies/polychromatic/run.py
    python studies/polychromatic/run.py --spread 0.5 --samples 15
    python studies/polychromatic/run.py --dim 2 -N 1024

Metrics go to results/comparison.json, focal cuts to comparison.npz, and the figure
next to them.
"""
import sys
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.comparison import run_beam_comparison


def _pop_option(argv, flag, cast):
    """Take `flag value` out of argv, so the shared study options can parse the rest."""
    if flag not in argv:
        return None
    i = argv.index(flag)
    value = cast(argv[i + 1])
    del argv[i:i + 2]
    return value


if __name__ == "__main__":
    argv = sys.argv[1:]
    spread, samples = _pop_option(argv, "--spread", float), _pop_option(argv, "--samples", int)

    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0], argv=argv)
    if spread is not None: config["spectrum"]["spread_pct"] = spread
    if samples is not None: config["spectrum"]["samples"] = samples
    run_beam_comparison(config, outdir)

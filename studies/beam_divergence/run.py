"""Beam divergence: a source at a finite distance, and a source of finite size.

    python studies/beam_divergence/run.py
    python studies/beam_divergence/run.py -N 20000

For each lens in the config: the focus under an incoherent beam with a Gaussian spread
of angles (an extended source), and through-focus scans for point sources at a series
of distances (a curved wavefront). Numbers go to results/beam_divergence.json, the
figure next to it.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.divergence import run_beam_divergence

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_beam_divergence(config, outdir)

"""Lens tilt: how far may the optical axis of the lens be off the beam direction?

    python studies/lens_tilt/run.py
    python studies/lens_tilt/run.py -N 20000

Each lens in the config is tilted in the focusing plane over a series of angles. A thin
lens would not notice; a lens with depth does, because the beam crosses its zones
obliquely. Every angle is evaluated with a thin lens of the projected thickness, with
the multislice model, and with the multislice model for the reversed lens, each at best
focus. Numbers and tolerances go to results/lens_tilt.json, the figure next to it.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.alignment import run_lens_tilt

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_lens_tilt(config, outdir)

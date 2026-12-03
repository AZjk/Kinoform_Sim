"""Thin-lens check: is the phase-screen model good enough for these lenses?

    python studies/thin_lens_check/run.py
    python studies/thin_lens_check/run.py -N 20000

Every other study collapses the lens onto one plane. This one also sends the wave
through the full thickness of the lens slice by slice (multislice) and compares the two
foci: for each case in the config at the design focal plane and at best focus, for a
series of slice thicknesses, and along the error sweeps listed under `sweeps`. Numbers
go to results/thin_lens_check.json and .npz, the figure next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.thicklens import run_thin_lens_check

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_thin_lens_check(config, outdir)

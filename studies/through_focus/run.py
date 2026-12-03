"""Through-focus scan: where each lens actually focuses, and how deep the focus is.

    python studies/through_focus/run.py
    python studies/through_focus/run.py -N 20000
    python studies/through_focus/run.py --config studies/through_focus/config_polychromatic.yaml

The other studies measure the spot at the design focal plane z = f. This one scans the
planes around it for every case in the config and reports the focal shift, the depth of
focus, and each metric at z = f and at best focus. Numbers go to
results/through_focus.json and .npz, the figure next to them.
"""
from pathlib import Path

from kinoform_sim.config import load_study
from kinoform_sim.evaluation.throughfocus import run_through_focus

if __name__ == "__main__":
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    run_through_focus(config, outdir)

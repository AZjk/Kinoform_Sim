"""Error summary: one figure with every error sweep that has been run, side by side.

    python studies/error_summary/run.py
    python studies/error_summary/run.py cap_height cap_floor zone_warping

Reads the saved results of the sweep studies; nothing is simulated here. With no
arguments it takes every study folder that holds a results/sweep.json. Sweeps drawn
together must share the same set of metrics.
"""
import sys
from pathlib import Path

from kinoform_sim.config import load_config
from kinoform_sim.evaluation.io import load_sweep
from kinoform_sim.plotting.sweeps import combined_entry, plot_sweeps_combined

STUDIES = Path(__file__).resolve().parent.parent


def main():
    names = sys.argv[1:] or sorted(p.parent.parent.name for p in STUDIES.glob("*/results/sweep.json"))
    if not names:
        sys.exit("No saved sweeps found. Run a sweep study first, e.g. python studies/cap_height/run.py")

    entries = []
    for name in names:
        results = STUDIES / name / "results"
        result = load_sweep(results)
        plot = load_config(results / "config_used.yaml").get("plot", {})
        entries.append(combined_entry(result, plot))
        print(f"Loaded {name}: {result.name}, {len(result.err_values)} points, {len(result.series)} series")

    outdir = Path(__file__).parent / "results"
    outdir.mkdir(exist_ok=True)
    plot_sweeps_combined(entries, outdir / "error_metrics_combined.png", suptitle="Error Metrics Combined")


if __name__ == "__main__":
    main()

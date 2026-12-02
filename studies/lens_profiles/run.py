"""Lens profiles: thickness profiles of the ideal lenses.

    python studies/lens_profiles/run.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from kinoform_sim.config import design_from_config, grid_from_config, load_study
from kinoform_sim.plotting.profiles import lens_error_profile, plot_full_lens_profile


def main():
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    grid = grid_from_config(config)

    for entry in config["profiles"]:
        entry = dict(entry)
        name = entry.pop("name")
        fig, ax = plt.subplots(figsize=(6, 4))
        lens_error_profile(design_from_config(config, entry), grid, ax=ax, savepath=outdir / f"{name}.png")
        plt.close(fig)

    surface = dict(config["surface"])
    grid_2d = grid.replace(N=surface.pop("N_2d"), dim=2)
    lens = design_from_config(config, surface).build(grid_2d.build())
    plot_full_lens_profile(lens, outdir / "lens_profile.png")


if __name__ == "__main__":
    main()

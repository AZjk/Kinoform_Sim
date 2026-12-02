"""Side view: intensity in the x-z plane as the beam passes through the lens and focuses.

    python studies/sideview/run.py

The field is recorded every `dz` along the box, so memory grows as N * Lz / dz.
"""
from pathlib import Path

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np

from kinoform_sim.config import design_from_config, grid_from_config, load_study
from kinoform_sim.evaluation.runner import make_beam
from kinoform_sim.evaluation.system import simulation_sideview


def main():
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    grid = grid_from_config(config)
    design = design_from_config(config)
    dz, lens_z = float(config["dz"]), float(config["lens_z"])
    assert design.f + lens_z <= grid.Lz, "the focus must lie inside the box"

    simulation = grid.build()
    source = make_beam(simulation, design.energy, w0=config["beam"].get("w0"))
    lens = design.build(simulation, z=lens_z)

    view = simulation_sideview(source, lens, z_max=grid.Lz, dz=dz)
    I = np.abs(view)**2
    np.savez_compressed(outdir / "sideview.npz", intensity=I.astype(np.float32),
                        extent=[0, grid.Lz, -grid.Lx / 2, grid.Lx / 2])

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(I, norm=colors.LogNorm(vmin=1e-5, vmax=I.max()),
                   extent=[0, grid.Lz, -grid.Lx*1e6 / 2, grid.Lx*1e6 / 2], #type: ignore
                   aspect="auto", origin="lower", cmap="inferno")
    if config.get("show_axes", False):
        cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.08)
        cbar.set_label("Intensity")
        ax.set(xlabel="z [m]", ylabel=r"x $[\mu m]$",
               title=rf"{design.name} (E={design.energy/1000} keV, f={design.f} m, R={design.R*1e6} $\mu m$) intensity")
    else:
        ax.set_xticks([]); ax.set_yticks([])

    out = outdir / "kinoform_sideview.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved side-view to {out}")


if __name__ == "__main__":
    main()

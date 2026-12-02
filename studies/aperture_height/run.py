"""Aperture height: width of the diffraction pattern behind a slit as the slit height changes.

    python studies/aperture_height/run.py

Saves the FWHM for every slit height and a snapshot of the last pattern.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kinoform_sim.config import grid_from_config, load_study, save_config, values_from_config
from kinoform_sim.evaluation.metrics import FWHM
from kinoform_sim.evaluation.runner import make_beam
from kinoform_sim.optics import AngularSpectrum, SingleSlit


def save_snapshot(wave, filename, title=None):
    """
    Save a snapshot figure of the last simulation run's wavefield.

    Shows the 2D intensity heatmap and the central horizontal slice through
    the peak, with the FWHM region highlighted on the slice.
    """
    I = wave.intensity()
    fwhm = FWHM(wave)

    if wave.dim == 1:
        X = wave.grid * wave.Rx
        peak_idx = int(np.argmax(I))
        x_peak = X[peak_idx]
        slice_I = I
        slice_x = X
    else:
        Xg, Yg = wave.grid
        Xg, Yg = Xg * wave.Rx, Yg * wave.Ry
        peak_idx = np.unravel_index(np.argmax(I), I.shape)
        x_peak = Xg[peak_idx]
        slice_I = I[peak_idx[0], :]
        slice_x = Xg[peak_idx[0], :]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if wave.dim == 2:
        extent = [Xg.min(), Xg.max(), Yg.min(), Yg.max()]
        im = axes[0].imshow(I, extent=extent, origin="lower", cmap="inferno")
        axes[0].axhline(Yg[peak_idx[0], 0], color="cyan", lw=0.8, ls="--") #type: ignore
        fig.colorbar(im, ax=axes[0], label="Intensity")
        axes[0].set(xlabel="x [m]", ylabel="y [m]", title="2D Intensity")
    else:
        axes[0].plot(X, I)
        axes[0].set(xlabel="x [m]", ylabel="Intensity", title="1D Intensity")

    axes[1].plot(slice_x, slice_I, color="k")
    axes[1].set(xlabel="x [m]", ylabel="Intensity",
                title=f"Central Slice (FWHM = {fwhm:.3e} m)")

    if np.isfinite(fwhm):
        x_left = x_peak - fwhm / 2
        x_right = x_peak + fwhm / 2
        I_half = np.max(slice_I) / 2
        axes[1].axhline(I_half, color="gray", ls=":", lw=0.8)
        axes[1].axvspan(x_left, x_right, color="orange", alpha=0.3,
                        label=f"FWHM = {fwhm:.3e} m")
        axes[1].axvline(x_left, color="orange", lw=1)
        axes[1].axvline(x_right, color="orange", lw=1)
        axes[1].legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def main():
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    grid = grid_from_config(config)
    heights = values_from_config(config["heights"])
    width, dz = float(config["slit_width"]), float(config["dz"])
    fwhm = np.zeros_like(heights)

    start = time.time()
    for i, h in enumerate(heights):
        simulation = grid.build()
        source = make_beam(simulation, config["beam"]["energy"])
        slit = SingleSlit(simulation, z=0.0, width=width, height=h)

        slit.transform(source)
        source.propagate(dz, AngularSpectrum(simulation))
        fwhm[i] = FWHM(source)
        if i % 10 == 0: print(f"Finished testing h={h} m...")
    print(f"Simulation took {time.time()-start:.3f} s")

    np.savez(outdir / "aperture.npz", heights=heights, fwhm=fwhm)
    save_config(config, outdir / "config_used.yaml")
    save_snapshot(source, outdir / "aperture_snapshot.png",
                  title=f"Snapshot: h={heights[-1]:.3e} m, dz={dz} m")

    fig, ax = plt.subplots()
    ax.plot(heights * 1e6, fwhm)
    ax.set(title="Aperture Height vs. FWHM", xlabel=r"Aperture Height $[\mu m]$", ylabel=r"FWHM $[m]$")
    fig.savefig(outdir / "aperture.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

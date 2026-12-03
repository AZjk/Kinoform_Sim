"""Figures for through-focus scans."""
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["plot_through_focus"]


def plot_through_focus(scans, savepath, max_columns=3):
    '''
    One x-z intensity map per case, then peak intensity and FWHM against defocus for
    all cases together. z is measured from the design focal plane; a dashed line marks
    it and a triangle marks each case's best focus. Every map shares the colour scale
    of the brightest case, so a dimmer focus looks dimmer.
    '''
    n = len(scans)
    ncols = min(max_columns, n)
    nrows = int(np.ceil(n / ncols))
    colors = plt.get_cmap("tab10")

    fig = plt.figure(figsize=(4.2 * ncols, 2.6 * nrows + 3.2), constrained_layout=True)
    gs = fig.add_gridspec(nrows + 1, 2 * ncols, height_ratios=[1] * nrows + [1.25])

    vmax = max(float(np.nanmax(s.intensity)) for s in scans)
    for i, s in enumerate(scans):
        ax = fig.add_subplot(gs[i // ncols, 2 * (i % ncols): 2 * (i % ncols) + 2])
        dz = (s.z - s.f) * 1e6
        im = ax.imshow(s.intensity.T, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax,
                       extent=[dz[0], dz[-1], s.x[0] * 1e9, s.x[-1] * 1e9])
        ax.axvline(0, color="white", lw=0.8, ls="--", alpha=0.7)
        ax.plot([s.focal_shift * 1e6], [s.x[0] * 1e9 * 0.92], marker="^", color="cyan", ms=6, clip_on=False)
        ax.set_title(s.name, color=colors(i % 10), fontsize=10)
        ax.set(xlabel=r"z $-$ f [$\mu$m]", ylabel="x [nm]")
        if i % ncols == ncols - 1 or i == n - 1:
            fig.colorbar(im, ax=ax, label="Intensity", fraction=0.046, pad=0.02)

    ax_peak = fig.add_subplot(gs[nrows, :ncols])
    ax_fwhm = fig.add_subplot(gs[nrows, ncols:])
    # Away from focus the spot breaks into lobes and its FWHM jumps between them. Only
    # the region around the minimum is meaningful, so larger values are left out.
    finite = np.concatenate([s.curves["fwhm"][np.isfinite(s.curves["fwhm"])] for s in scans])
    fwhm_limit = 4 * np.nanmin(finite) if finite.size else np.inf

    for i, s in enumerate(scans):
        dz, color = (s.z - s.f) * 1e6, colors(i % 10)
        ax_peak.plot(dz, s.curves["I_max"], color=color, lw=1.6, label=s.name)
        ax_peak.plot([s.focal_shift * 1e6], [s.best["I_max"]], marker="^", color=color, ms=7)
        fwhm = np.where(s.curves["fwhm"] <= fwhm_limit, s.curves["fwhm"], np.nan)
        ax_fwhm.plot(dz, fwhm * 1e9, color=color, lw=1.6, label=s.name)
        if np.isfinite(s.best["fwhm"]):
            ax_fwhm.plot([s.focal_shift * 1e6], [s.best["fwhm"] * 1e9], marker="^", color=color, ms=7)

    for ax in (ax_peak, ax_fwhm):
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.set(xlabel=r"z $-$ f [$\mu$m]")
    ax_peak.set(ylabel="Peak intensity", title="Peak intensity through focus")
    ax_peak.legend(fontsize=8)
    ax_fwhm.set(ylabel="FWHM [nm]", title="Spot size through focus")
    if np.isfinite(fwhm_limit):
        ax_fwhm.set_ylim(0, fwhm_limit * 1e9)

    fig.savefig(savepath, dpi=130)
    plt.close(fig)
    print(f"Saved through-focus figure to {savepath}")

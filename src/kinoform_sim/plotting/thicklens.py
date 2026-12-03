"""Figure for the thin-lens check: thin-lens model against the multislice model."""
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["plot_thin_lens_check"]

THIN, THICK, REVERSED = "#257de0", "#f47230", "#00b894"


def plot_thin_lens_check(comparisons, convergence, sweeps, savepath, max_profiles=3):
    '''
    Top row: focal intensity at best focus for the first `max_profiles` cases, thin-lens
    model (solid) against multislice (dashed). Bottom row: efficiency against the error
    magnitude for every sweep with both models, then the efficiency of the multislice
    model against slice thickness. The two models differ in line style and marker as
    well as in colour.
    '''
    shown = comparisons[:max_profiles]
    bottom = len(sweeps) + (1 if convergence else 0)
    ncols = max(len(shown), bottom, 1)
    nrows = 2 if bottom else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.3 * nrows), constrained_layout=True,
                             squeeze=False)

    for ax, c in zip(axes[0], shown):
        i_thin = int(np.argmin(np.abs(c.thin.z - c.thin.best["z"])))
        i_thick = int(np.argmin(np.abs(c.thick.z - c.thick.best["z"])))
        x = c.thin.x * 1e9
        ax.plot(x, c.thin.intensity[i_thin], color=THIN, lw=1.6, label="thin lens")
        ax.plot(x, c.thick.intensity[i_thick], color=THICK, lw=1.6, ls="--", label="multislice")
        half = 4 * c.thin.best["fwhm"] * 1e9
        if np.isfinite(half):
            ax.set_xlim(-half, half)
        ax.set(xlabel="x [nm]", ylabel="Intensity", title=f"{c.name} ({c.thickness*1e6:.0f} $\\mu$m thick)")
        ax.legend(fontsize=8)
    for ax in axes[0][len(shown):]:
        ax.axis("off")

    if bottom:
        row = list(axes[1])
        for ax, s in zip(row, sweeps):
            x = np.asarray(s["values"]) * s["x_scale_factor"]
            ax.plot(x, s["thin"]["focal_efficiency"], color=THIN, lw=1.6, marker="o", ms=3, label="thin lens")
            ax.plot(x, s["thick"]["focal_efficiency"], color=THICK, lw=1.6, ls="--", marker="s", ms=3,
                    label="multislice")
            if "thick_reversed" in s:
                ax.plot(x, s["thick_reversed"]["focal_efficiency"], color=REVERSED, lw=1.6, ls=":", marker="^",
                        ms=3, label="multislice, lens reversed")
            ax.set(xlabel=s["xlabel"], ylabel="Focal efficiency", title=s["name"])
            ax.legend(fontsize=8)
        used = len(sweeps)
        if convergence:
            ax = row[used]
            dz = np.array([r["slice_thickness"] for r in convergence]) * 1e9
            eff = np.array([r["eff"] for r in convergence])
            ax.semilogx(dz, eff, color=THICK, marker="s", ms=4)
            # a window of +/- 1 % around the finest slicing, so that noise is not blown up
            finest = eff[np.argmin(dz)]
            ax.set(xlabel="Slice thickness [nm]", ylabel="Focal efficiency", title="Slice convergence",
                   ylim=(0.99 * finest, 1.01 * finest))
            ax.ticklabel_format(axis="y", useOffset=False)
            used += 1
        for ax in row[used:]:
            ax.axis("off")

    fig.savefig(savepath, dpi=150)
    plt.close(fig)
    print(f"Saved thin-lens check figure to {savepath}")

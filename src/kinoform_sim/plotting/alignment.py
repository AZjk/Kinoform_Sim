"""Figure for the lens-tilt study."""
import matplotlib.pyplot as plt

__all__ = ["plot_lens_tilt"]

STYLES = {"projected": ("#257de0", "-", "thin lens, projected thickness"),
          "multislice": ("#f47230", "--", "multislice"),
          "multislice_reversed": ("#00b894", ":", "multislice, lens reversed")}


def plot_lens_tilt(sweeps, savepath):
    """Focal efficiency (top) and FWHM (bottom) at best focus against the tilt, one column per lens."""
    fig, axes = plt.subplots(2, len(sweeps), figsize=(3.4 * len(sweeps), 5.2), squeeze=False,
                             sharex="col", constrained_layout=True)
    for column, sweep in zip(axes.T, sweeps):
        tilt = sweep.tilts * 1e3
        for model, data in sweep.models.items():
            color, linestyle, label = STYLES[model]
            column[0].plot(tilt, data["best"]["eff"], color=color, ls=linestyle, lw=1.6, label=label)
            column[1].plot(tilt, data["best"]["fwhm"] * 1e9, color=color, ls=linestyle, lw=1.6)
        column[0].set(title=sweep.name, ylabel="Focal efficiency at best focus", ylim=(0, None))
        column[1].set(xlabel="Tilt [mrad]", ylabel="FWHM at best focus [nm]")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(savepath, dpi=130)
    plt.close(fig)
    print(f"Saved tilt figure to {savepath}")

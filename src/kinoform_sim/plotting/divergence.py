"""Figure for the beam-divergence study."""
import matplotlib.pyplot as plt
import numpy as np

__all__ = ["plot_beam_divergence"]

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def plot_beam_divergence(results, savepath):
    """Left: FWHM against the angular spread of the beam. Right: focal shift against the source distance."""
    fig, (ax_spread, ax_shift) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for result, color in zip(results, COLORS):
        spread = result["angular_spread"]
        sigma = np.asarray(spread["sigma"]) * 1e6
        ax_spread.plot(sigma, np.asarray(spread["fwhm"]) * 1e9, color=color, lw=1.6, label=result["name"])
        ax_spread.plot(sigma, np.asarray(spread["fwhm_quadrature"]) * 1e9, color=color, lw=0.9, ls="--")

        rows = [row for row in result["source_distance"] if np.isfinite(row["source_distance"])]
        if rows:
            p = [row["source_distance"] for row in rows]
            ax_shift.plot(p, [row["focal_shift"] * 1e6 for row in rows], "o", color=color, label=result["name"])
            ax_shift.plot(p, [row["expected_shift"] * 1e6 for row in rows], color=color, lw=0.9, ls="--")
    ax_spread.set(xlabel=r"rms angular spread [$\mu$rad]", ylabel="FWHM [nm]", yscale="log",
                  title="Source size (dashed: sum in quadrature)")
    ax_shift.set(xlabel="Source distance [m]", ylabel=r"Focal shift [$\mu$m]", xscale="log", yscale="log",
                 title="Source distance (dashed: thin-lens equation)")
    ax_spread.legend(fontsize=8)
    fig.savefig(savepath, dpi=130)
    plt.close(fig)
    print(f"Saved divergence figure to {savepath}")

"""Lens thickness-profile figures, with and without fabrication errors."""
import numpy as np
import matplotlib.pyplot as plt

from ..optics import XrayParabolicLens

__all__ = ["visualize_error", "lens_error_profile", "plot_full_lens_profile"]


def visualize_error(lens, errors, ax=None, show=False, labels={},
                    R_min=None, R_max=None, savepath=None):
    '''
    Apply one or more errors to `lens` and plot the perturbed profile with the
    pristine (pre-error) profile overlaid as a faint dashed line.

    args
    - lens:    a built ThinLens (Kinoform / FZP / ...) whose `.profile` has been
               initialized. The lens is mutated in place by `add_error`.
    - errors:  list of (error_func, kwargs) tuples applied in order, mirroring
               `lens.add_error(error_func, **kwargs)` from `error_test.py`.
               A single (error_func, kwargs) tuple is also accepted.
    - ax:      optional matplotlib Axes to draw into.
    - savepath: optional path to save the figure.
    - title:   optional axis title.
    - R_min, R_max: optional x-axis limits in metres (default +/- lens.R).
    '''
    if isinstance(errors, tuple) and len(errors) == 2 and callable(errors[0]):
        errors = [errors]

    if lens.simulation.dim == 1:
        x = np.asarray(lens.grid)
    else:
        X, _ = lens.grid
        cy = X.shape[0] // 2
        x = np.asarray(X[cy, :])

    def _slice(profile):
        p = np.asarray(profile)
        return p if p.ndim == 1 else p[p.shape[0] // 2, :]

    original = _slice(lens.profile).copy()

    if errors is not None:
        for error_func, kwargs in errors:
            lens.add_error(error_func, **(kwargs or {}))

    perturbed = _slice(lens.profile)

    if R_min is None: R_min = -lens.R
    if R_max is None: R_max =  lens.R
    mask = (x >= R_min) & (x <= R_max)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.get_figure()
        
    title=labels.get("title", None)
    x_scale_factor = labels.get("x_scale_factor", 1.0)
    y_scale_factor = labels.get("y_scale_factor", 1.0)
    xlabel = labels.get("xlabel", None)
    ylabel = labels.get("ylabel", None)
    

    ax.fill_between(x[mask]*x_scale_factor, 0, perturbed[mask]*y_scale_factor, color="steelblue", alpha=0.5)
    # ax.plot(x[mask], perturbed[mask], color="navy", lw=1, alpha=0.8, label="with error")
    ax.plot(x[mask]*x_scale_factor, original[mask]*y_scale_factor, color="black", lw=0.8,
            alpha=0.5, label="ideal")
    ax.axhline(0, color="black", lw=0.5)

    if show:
        ax.set(xlabel=xlabel, ylabel=ylabel,
            title=title)
        ax.legend(loc="best", fontsize=8)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])
        ax.set_yticks([])
        ax.set_yticklabels([])
        
    ax.set_xlim(R_min*x_scale_factor, R_max*x_scale_factor)
    ax.set_ylim((0, None)) #type: ignore
    if savepath is not None:
        fig.savefig(savepath)
        print(f"Saved error-visualization figure to {savepath}.")

    return ax



def lens_error_profile(design, grid, errors=None, ax=None, r_limit=False, title=None, show=False,
                       savepath=None):
    """Draw the profile of `design` on `grid` with `errors` applied over the ideal profile.

    `errors` is a list of ``(error_model, kwargs)``. With `r_limit` only the outermost
    four zones are shown. Returns the axes.
    """
    lens = design.build(grid.build())

    labels = {
        "xlabel": r"x [$\mu$m]",
        "ylabel": r"thickness [$\mu$m]",
        "x_scale_factor": 1e6,
        "y_scale_factor": 1e6,
        "title": title,
    }

    if isinstance(lens, XrayParabolicLens):
        return visualize_error(lens, errors, ax=ax, labels=labels, show=show, savepath=savepath)

    print("Outer zone width:", lens.zone_widths[-1])
    print("Outer zone aspect ratio:", lens.height / lens.zone_widths[-1])

    r_min = lens.zone_locations[-5] if r_limit else None
    ax = visualize_error(lens, errors, ax=ax, R_min=r_min, labels=labels, show=show, savepath=savepath)

    # the errors may have changed the outer zone
    height, outer_width = lens.zone_heights[-1], lens.zone_widths[-1]
    print("Outer zone width:", outer_width)
    print("Outer zone aspect ratio:", height / outer_width)
    return ax


def plot_full_lens_profile(lens, savepath):
    print("Plotting full lens profile...")

    x_sf = 1e6          # m -> µm on lateral axes
    z_sf = 1e6          # m -> nm on thickness axis

    labels = {
        "label":          type(lens).__name__,
        "xlabel":         r"x [$\mu$m]",
        "y_axis_label":   r"y [$\mu$m]",
        "x_scale_factor": x_sf,
        "y_scale_factor": z_sf,
        "ylabel": None,
        "title": None,
        "cmap":           "viridis",
        "elev":           30,
        "azim":           -55,
        "z_aspect":       0.5,
    }

    fig = plt.figure(figsize=(10, 3), layout="constrained")
    gs  = fig.add_gridspec(1, 2, width_ratios=[1, 0.8])

    ax3d_placeholder = fig.add_subplot(gs[0, 0])
    ax2d             = fig.add_subplot(gs[0, 1])

    
    ## 3-D plot
    lens.plot_profile(ax=ax3d_placeholder, labels=labels, _3d=True)
    
    # 2-D copy
    lens_copy = lens.copy(dim=1)
    labels["ylabel"] = r"thickness [$\mu$m]"
    lens_copy.plot_profile(ax=ax2d,             labels=labels, _3d=False, R_min=-1.01*lens.R, R_max=1.01*lens.R)
    
    fig.suptitle(rf"{type(lens).__name__} profile (f={lens.f:.3g} m, R={lens.R*1e6:.3g} $\mu$m)",)

    fig.savefig(savepath, dpi=150)
    plt.close(fig)
    print(f"Saved lens profile to {savepath}")

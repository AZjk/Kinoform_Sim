"""Figures for error sweeps.

The low-level functions (`plot_sweep`, `plot_sweeps_combined`) take raw arrays and a
`labels` dictionary. The `plot_sweep_*` wrappers take a
:class:`~kinoform_sim.evaluation.sweep.SweepResult` and are what the studies call.
"""
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["plot_sweep", "plot_sweeps_combined", "series_style", "sweep_labels",
           "plot_sweep_row", "plot_sweep_split", "plot_sweep_slices", "plot_sweep_figures",
           "combined_entry"]

# axis label and display scale for each metric
METRIC_AXES = {
    "focal_efficiency": ("Focal Efficiency", 1.0),
    "FWHM": (r"FWHM $[nm]$", 1e9),
    "strehl_ratio": ("Strehl Ratio", 1.0),
    "max_intensity": (r"$I_{max}$", 1.0),
    "mean_intensity": (r"$I_{mean}$", 1.0),
    "total_power": ("Total Power", 1.0),
}

DESIGN_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def _draw_band(ax, x, center, spread, scale, color, alpha):
    """Shade center +/- spread (one standard deviation over seeds)."""
    center, spread = np.asarray(center) * scale, np.asarray(spread) * abs(scale)
    ax.fill_between(x, center - spread, center + spread, color=color or "gray", alpha=0.2 * alpha, lw=0)


def _draw_sweep_row(ax_row, err, vals, labels, row_title=None,
                    refs=None, metrics=None, spreads=None):
    '''Draw one sweep (all metrics) into the provided row of axes.

    Axis-limit controls (all optional, keyed in `labels`):
      - "xlim": list per metric of (lo, hi) tuples or None
      - "ylim": list per metric of (lo, hi) tuples or None (takes precedence)
      - "ylim_spread": list per metric of fractional half-widths of the reference
        value (e.g. 0.2 -> +/-20% of ref). When set, ylim is drawn as
        [ref*(1-spread), ref*(1+spread)] * y_scale_factor. Use None to skip.
      - "ref_series_idx": index into `refs` (per-E_off) to use as the baseline
        for ylim_spread. Defaults to the "design" series inferred from labels,
        or 0.
    '''
    n_metrics = len(vals[0])
    n_series  = len(vals)

    xlabel  = labels.get("xlabel",  [""] * n_metrics)
    ylabel  = labels.get("ylabel",  [""] * n_metrics)
    xscale  = labels.get("xscale",  ["linear"] * n_metrics)
    yscale  = labels.get("yscale",  ["linear"] * n_metrics)
    x_scale_factor  = labels.get("x_scale_factor",  1.0)
    y_scale_factor = labels.get("y_scale_factor", [1.0] * n_metrics)
    xlim        = labels.get("xlim",        [None] * n_metrics)
    ylim        = labels.get("ylim",        [None] * n_metrics)
    ylim_spread = labels.get("ylim_spread", [None] * n_metrics)

    label     = labels.get("label",     [""]     * n_series)
    marker    = labels.get("marker",    [None]    * n_series)
    color     = labels.get("color",     [None]   * n_series)
    linestyle = labels.get("linestyle", ["-"]    * n_series)
    alpha     = labels.get("alpha",     [1.0]    * n_series)
    linewidth = labels.get("linewidth", [1.5]    * n_series)
    zorder    = labels.get("zorder",    [2]      * n_series)

    err_plot = np.asarray(err) * x_scale_factor

    for i, val in enumerate(vals):
        for j, metric in enumerate(val):
            ax_row[j].plot(err_plot, np.asarray(metric) * y_scale_factor[j],
                           color=color[i], marker=marker[i], label=label[i],
                           linestyle=linestyle[i], alpha=alpha[i],
                           linewidth=linewidth[i], zorder=zorder[i])
            if spreads is not None and spreads[i] is not None:
                _draw_band(ax_row[j], err_plot, metric, spreads[i][j], y_scale_factor[j], color[i], alpha[i])
            ax_row[j].set(xlabel=xlabel[j], ylabel=ylabel[j],
                          xscale=xscale[j], yscale=yscale[j])

    # Pick the reference series for ylim_spread (prefer the "design" series
    # inferred from label text, else the widest linewidth, else 0).
    if refs:
        ref_idx = labels.get("ref_series_idx")
        if ref_idx is None:
            for i, lbl in enumerate(label):
                if isinstance(lbl, str) and "design" in lbl.lower():
                    ref_idx = i; break
        if ref_idx is None:
            try: ref_idx = int(np.argmax(linewidth))
            except Exception: ref_idx = 0
        ref_for_row = refs[ref_idx] if 0 <= ref_idx < len(refs) else None
    else:
        ref_for_row = None

    invert_x = labels.get("invert_x", False)

    for j in range(n_metrics):
        if xlim[j] is not None:
            ax_row[j].set_xlim(xlim[j])
        if ylim[j] is not None:
            ax_row[j].set_ylim(ylim[j])
        elif ylim_spread[j] is not None and ref_for_row is not None and metrics:
            m_name = metrics[j]
            ref_v = ref_for_row.get(m_name)
            if ref_v is not None and np.isfinite(ref_v):
                spread = float(ylim_spread[j]*ref_v)
                lo = (ref_v - spread) * y_scale_factor[j]
                hi = (ref_v + spread) * y_scale_factor[j]
                ax_row[j].set_ylim(lo, hi)
        if invert_x:
            ax_row[j].invert_xaxis()

    if any(lbl for lbl in label):
        ax_row[-1].legend()

    if row_title:
        # left-side row label, doesn't disturb per-axis titles
        ax_row[0].set_ylabel(f"{row_title}\n{ax_row[0].get_ylabel()}")


def plot_sweep(err, vals, labels, savepath, refs=None, metrics=None, spreads=None):
    if not isinstance(vals, list): vals = [vals]
    assert isinstance(vals, list)
    n_metrics = len(vals[0])

    fig, ax = plt.subplots(1, n_metrics, figsize=(4.5*n_metrics, 4), constrained_layout=True, squeeze=False)
    fig.suptitle(labels.get("title", ""))
    _draw_sweep_row(ax[0], err, vals, labels, refs=refs, metrics=metrics, spreads=spreads)

    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved sweep figure to {savepath}.")


def _draw_sweep_column(ax_col, err, vals, labels, col_title=None,
                       refs=None, metrics=None, spreads=None):
    '''Draw one sweep (all metrics) into the provided column of axes.

    Vertical transpose of `_draw_sweep_row`: metric j is drawn into ax_col[j].
    Supports the same axis-limit controls documented on `_draw_sweep_row`.
    '''
    n_metrics = len(vals[0])
    n_series  = len(vals)

    xlabel  = labels.get("xlabel",  [""] * n_metrics)
    ylabel  = labels.get("ylabel",  [""] * n_metrics)
    xscale  = labels.get("xscale",  ["linear"] * n_metrics)
    yscale  = labels.get("yscale",  ["linear"] * n_metrics)
    x_scale_factor  = labels.get("x_scale_factor",  1.0)
    y_scale_factor = labels.get("y_scale_factor", [1.0] * n_metrics)
    xlim        = labels.get("xlim",        [None] * n_metrics)
    ylim        = labels.get("ylim",        [None] * n_metrics)
    ylim_spread = labels.get("ylim_spread", [None] * n_metrics)

    label     = labels.get("label",     [""]     * n_series)
    marker    = labels.get("marker",    [None]    * n_series)
    color     = labels.get("color",     [None]   * n_series)
    linestyle = labels.get("linestyle", ["-"]    * n_series)
    alpha     = labels.get("alpha",     [1.0]    * n_series)
    linewidth = labels.get("linewidth", [1.5]    * n_series)
    zorder    = labels.get("zorder",    [2]      * n_series)

    err_plot = np.asarray(err) * x_scale_factor

    for i, val in enumerate(vals):
        for j, metric in enumerate(val):
            ax_col[j].plot(err_plot, np.asarray(metric) * y_scale_factor[j],
                           color=color[i], marker=marker[i], label=label[i],
                           linestyle=linestyle[i], alpha=alpha[i],
                           linewidth=linewidth[i], zorder=zorder[i])
            if spreads is not None and spreads[i] is not None:
                _draw_band(ax_col[j], err_plot, metric, spreads[i][j], y_scale_factor[j], color[i], alpha[i])
            ax_col[j].set(xlabel=xlabel[j], ylabel=ylabel[j],
                          xscale=xscale[j], yscale=yscale[j])

    invert_x = labels.get("invert_x", False)
    if invert_x:
        for j in range(n_metrics):
            ax_col[j].invert_xaxis()

    if any(lbl for lbl in label):
        ax_col[0].legend()

    if col_title:
        ax_col[0].set_title(f"{col_title}\n{ax_col[0].get_title()}")


def plot_sweeps_combined(sweeps, savepath, suptitle=""):
    '''
    Combine multiple sweeps into a single figure: one column per sweep, rows
    are metric fields. x-axis is shared down each column (same error units)
    and y-axis is shared across each row (same metric).

    `sweeps` is a list of dicts with keys: name, err, vals, labels, and optionally
    refs (list of {metric: value} per series), metrics (metric-name tuple) and
    spreads (same layout as vals; drawn as a +/- 1 standard deviation band).
    '''
    if not sweeps:
        print("No sweeps to combine; skipping combined figure.")
        return
    n_cols = len(sweeps)
    n_metrics = len(sweeps[0]["vals"][0])

    fig, ax = plt.subplots(n_metrics, n_cols,
                           figsize=(4.5*n_cols, 4*n_metrics),
                           sharex="col", sharey="row",
                           constrained_layout=True, squeeze=False)
    if suptitle:
        fig.suptitle(suptitle)

    for c, sw in enumerate(sweeps):
        _draw_sweep_column(ax[:, c], sw["err"], sw["vals"], sw["labels"],
                           col_title=sw["name"],
                           refs=sw.get("refs"), metrics=sw.get("metrics"), spreads=sw.get("spreads"))

    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved combined sweep figure to {savepath}.")


# ---------------------------------------------------------------------------
# SweepResult wrappers
# ---------------------------------------------------------------------------

def series_style(result):
    '''
    Per-series line styling for a sweep with several designs and energies.

    color     -> per-energy (design energy = black, off-energy = gray)
    linestyle -> per-design (first design solid, others dashed/dotted/...)
    '''
    designs = list(dict.fromkeys(s.design for s in result.series))
    energies = list(dict.fromkeys(s.energy for s in result.series))
    linestyles = ["-", "--", ":", "-."]

    # the design energy is the one every design is illuminated at first
    design_E = result.series[0].energy
    style = {key: [] for key in ("label", "color", "linestyle", "alpha", "linewidth", "zorder")}
    for s in result.series:
        on_design = s.energy == design_E
        E_label = f"E={s.energy/1000} keV" + (" (design)" if on_design else "")
        if len(designs) == 1:
            label = E_label
        elif len(energies) == 1:
            label = s.design
        else:
            label = f"{s.design}, {E_label}"
        style["label"].append(label)
        style["color"].append("black" if on_design else "gray")
        style["alpha"].append(1.0 if on_design else 0.55)
        style["linewidth"].append(1.8 if on_design else 1.0)
        style["zorder"].append(3 if on_design else 2)
        style["linestyle"].append(linestyles[designs.index(s.design) % len(linestyles)])
    return style


def _per_metric(value, n_metrics):
    """A config entry given once applies to every metric."""
    return list(value) if isinstance(value, (list, tuple)) else [value] * n_metrics


def sweep_labels(result, plot=None):
    '''
    `labels` dictionary for `plot_sweep` from a result and the `plot:` section of its config.

    Recognised keys: title, xlabel, x_scale_factor, xscale, yscale, xlim, ylim,
    ylim_spread, invert_x. Per-metric entries may be a single value or one per metric.
    '''
    plot = dict(plot or {})
    n = len(result.metrics)
    axes = [METRIC_AXES.get(m, (m, 1.0)) for m in result.metrics]

    labels = {
        **series_style(result),
        "title": plot.get("title", result.name),
        "xlabel": _per_metric(plot.get("xlabel", result.param), n),
        "ylabel": [a[0] for a in axes],
        "x_scale_factor": plot.get("x_scale_factor", 1.0),
        "y_scale_factor": [a[1] for a in axes],
        "xscale": _per_metric(plot.get("xscale", "linear"), n),
        "yscale": _per_metric(plot.get("yscale", "linear"), n),
        "invert_x": plot.get("invert_x", False),
    }
    for key in ("xlim", "ylim", "ylim_spread"):
        if key in plot:
            labels[key] = _per_metric(plot[key], n)
    return labels


def _vals_refs(result):
    vals = [[s.values[m] for m in result.metrics] for s in result.series]
    refs = [s.reference for s in result.series]
    return vals, refs


def _spreads(result):
    """Standard deviation over seeds per series and metric, or None for an unseeded sweep."""
    if not any(s.spread for s in result.series):
        return None
    return [[s.spread[m] for m in result.metrics] if s.spread else None for s in result.series]


def _seed_note(result):
    return f" (mean and std of {len(result.seeds)} seeds)" if result.seeds else ""


def plot_sweep_row(result, savepath, plot=None):
    """One panel per metric, one curve per (design, energy) series."""
    vals, refs = _vals_refs(result)
    labels = sweep_labels(result, plot)
    labels["title"] = labels["title"] + _seed_note(result)
    plot_sweep(result.err_values, vals, labels, savepath,
               refs=refs, metrics=result.metrics, spreads=_spreads(result))


def combined_entry(result, plot=None):
    """Entry for `plot_sweeps_combined`, which draws several sweeps as columns of one figure."""
    vals, refs = _vals_refs(result)
    return {"name": result.name, "err": result.err_values, "vals": vals,
            "labels": sweep_labels(result, plot), "refs": refs, "metrics": result.metrics,
            "spreads": _spreads(result)}


def plot_sweep_split(result, savepath, plot=None):
    '''
    Focal efficiency of every design on one panel, and the FWHM of each design on its
    own panel so that designs with very different spot sizes stay readable. Dashed
    lines mark the error-free reference.
    '''
    plot = dict(plot or {})
    xlabel = plot.get("xlabel", "Error")
    x_scale_factor = plot.get("x_scale_factor", 1.0)
    xscale = plot.get("xscale", "linear")
    invert_x = plot.get("invert_x", False)

    series = [s for s in result.series if s.energy == result.series[0].energy]
    err_plot = result.err_values * x_scale_factor

    fig = plt.figure(figsize=(6, 1.5 * max(2, len(series))), constrained_layout=True)
    gs = fig.add_gridspec(len(series), 2)
    ax_eff = fig.add_subplot(gs[:, 0])
    fwhm_axes = [fig.add_subplot(gs[0, 1])]
    fwhm_axes += [fig.add_subplot(gs[i, 1], sharex=fwhm_axes[0]) for i in range(1, len(series))]

    for i, (s, ax_f) in enumerate(zip(series, fwhm_axes)):
        color = DESIGN_COLORS[i % len(DESIGN_COLORS)]
        ref_eff, ref_fwhm = s.reference["focal_efficiency"], s.reference["FWHM"]

        ax_eff.plot(err_plot, s.values["focal_efficiency"], color=color, label=s.design,
                    linewidth=1.8, zorder=2)
        if s.spread:
            _draw_band(ax_eff, err_plot, s.values["focal_efficiency"], s.spread["focal_efficiency"], 1.0, color, 1.0)
            _draw_band(ax_f, err_plot, s.values["FWHM"], s.spread["FWHM"], 1e9, color, 1.0)
        if np.isfinite(ref_eff):
            ax_eff.axhline(ref_eff, color=color, lw=0.9, ls="--", alpha=0.5)

        ax_f.plot(err_plot, s.values["FWHM"] * 1e9, color=color, label=s.design,
                  linewidth=1.8, zorder=2)
        if np.isfinite(ref_fwhm):
            ax_f.axhline(ref_fwhm * 1e9, color=color, lw=0.9, ls="--", alpha=0.5)

        ymean = np.mean(ref_fwhm)*1e9
        ax_f.set(ylabel="FWHM [nm]", xscale=xscale, ylim=(0.5*ymean, 1.5*ymean))
        ax_f.legend(fontsize=8)
        ax_f.xaxis.set_inverted(invert_x)
        if ax_f is not fwhm_axes[-1]:
            plt.setp(ax_f.get_xticklabels(), visible=False)

    ax_eff.set(xlabel=xlabel, ylabel="Focal Efficiency", xscale=xscale)
    ax_eff.legend(fontsize=8)
    ax_eff.xaxis.set_inverted(invert_x)
    fwhm_axes[-1].set(xlabel=xlabel)

    design_names = " vs ".join(s.design for s in series)
    fig.suptitle(rf"{result.name}: {design_names} (E={series[0].energy/1000} keV)" + _seed_note(result),
                 fontsize=9 if result.seeds else None)
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved error metrics plot to {savepath}")


def plot_sweep_slices(result, savepath, plot=None):
    '''
    Focal intensity cuts for a few error values, one panel per design, each cut
    coloured by error magnitude with its FWHM span highlighted. The dashed black curve
    is the error-free reference. Needs a sweep run with `keep_profiles`.
    '''
    from ..evaluation.metrics import FWHM

    plot = dict(plot or {})
    xlabel = plot.get("xlabel", "Error")
    x_scale_factor = plot.get("x_scale_factor", 1.0)

    series = [s for s in result.series if s.energy == result.series[0].energy]
    if any(s.profiles is None for s in series):
        raise ValueError("No intensity profiles in this sweep; run it with keep_profiles > 0.")

    def _fwhm(x, I):
        # FWHM only needs intensity(), dim, grid and Rx
        cut = type("Cut", (), {"dim": 1, "grid": x, "Rx": 1.0, "intensity": lambda self: I})()
        try:
            return FWHM(cut)
        except Exception:
            return np.nan

    indices = series[0].profiles["indices"]
    scaled = result.err_values[indices] * x_scale_factor
    cmap = plt.get_cmap("plasma")
    norm_c = plt.Normalize(vmin=scaled.min(), vmax=scaled.max()) #type: ignore

    fig, axes = plt.subplots(1, len(series), figsize=(6 * len(series), 4),
                             constrained_layout=True, squeeze=False)
    for ax, s in zip(axes[0], series):
        x, I_ref = s.profiles["x"], s.profiles["reference"]
        ref_fwhm = _fwhm(x, I_ref)
        ax.plot(x * 1e9, I_ref / I_ref.max(), color="black", lw=1.6, ls="--", label="Reference", zorder=10)
        if np.isfinite(ref_fwhm):
            ax.axvspan(-ref_fwhm / 2 * 1e9, ref_fwhm / 2 * 1e9, color="black", alpha=0.07, zorder=0)
        scale = ref_fwhm if np.isfinite(ref_fwhm) else np.ptp(x) / 20

        for idx, I in zip(indices, s.profiles["intensity"]):
            label_val = result.err_values[idx] * x_scale_factor
            color = cmap(norm_c(label_val))
            ax.plot(x * 1e9, I / I_ref.max(), color=color, lw=1.1, label=f"{label_val:.3g}", alpha=0.85)

            fwhm = _fwhm(x, I)
            if np.isfinite(fwhm):
                ax.axhline(0.5 * I.max() / I_ref.max(), color=color, lw=0.7, ls=":", alpha=0.5)
                ax.axvspan(-fwhm / 2 * 1e9, fwhm / 2 * 1e9, color=color, alpha=0.08)

        xlim = 10 * scale * 1e9
        ax.set(xlabel=r"x [nm]", ylabel="Normalised Intensity", title=s.design, xlim=(-xlim, xlim))
        ax.legend(fontsize=7, title=xlabel, title_fontsize=7, loc="upper right", ncol=2)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_c)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label=xlabel, fraction=0.046, pad=0.04)

    fig.suptitle(rf"{result.name}: intensity slices (E={series[0].energy/1000} keV)")
    fig.savefig(savepath)
    plt.close(fig)
    print(f"Saved intensity-slice plot to {savepath}")


def plot_sweep_figures(result, config, designs, grid, outdir):
    '''
    Draw the figures the `plot:` section of a sweep config asks for.

    style:          "row" (default; one panel per metric) or "split" (efficiency +
                    one FWHM panel per design)
    slices:         number of intensity cuts to keep and draw (0 = none)
    sample_profile: also draw the lens profile at the middle error value
    '''
    from pathlib import Path
    from ..optics import get_error
    from .profiles import lens_error_profile

    outdir = Path(outdir)
    plot = config.get("plot", {})
    stem = result.name.lower().replace(" ", "_")

    if plot.get("style", "row") == "split":
        plot_sweep_split(result, outdir / f"{stem}_metrics.png", plot)
    else:
        plot_sweep_row(result, outdir / f"{stem}_metrics.png", plot)

    if plot.get("slices", 0):
        plot_sweep_slices(result, outdir / f"{stem}_slices.png", plot)

    if plot.get("sample_profile", False):
        mid = float(result.err_values[len(result.err_values) // 2])
        kwargs = {result.param: mid, **result.error_kwargs}
        if result.seeds:
            kwargs["seed"] = result.seeds[0]
        errors = [(get_error(result.error), kwargs)]
        fig, ax = plt.subplots(figsize=(5, 2.5))
        lens_error_profile(designs[0], grid, errors, ax=ax, title=f"Sample Profile: {result.name}",
                           show=True, savepath=outdir / f"{stem}_profile.png")
        plt.close(fig)

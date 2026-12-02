"""Figures for lens and beam comparisons.

Every function takes `results`, a mapping ``name -> (focal_wave, lens, labels)`` as
produced by :mod:`kinoform_sim.evaluation.comparison`.
"""
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["plot_lens_comparison_1D", "plot_lens_comparison_2D",
           "plot_beam_comparison_1D", "plot_beam_comparison_2D"]


def plot_lens_comparison_1D(results, savepath, mark_fwhm=False):
    '''
    Plot lens profile, lens phase, focal-plane intensity, and a zoomed
    central cut for an arbitrary set of lenses.

    `results` maps label -> (focal_wave, lens, labels). One row per lens,
    four columns: profile, phase, focal intensity, central cut (log-scale,
    clipped near the geometric focus).
    '''
    n_lenses = len(results)
    if n_lenses == 0: raise Exception("No lenses added.")

    figw, figh_per_row = 8, 2.0
    fig, ax = plt.subplots(
        nrows=n_lenses, ncols=2,
        figsize=(figw, figh_per_row * n_lenses),
        squeeze=False,
        constrained_layout=True,
    )
    # title_fs = min(figw, figh_per_row) * 7.5#max(6, min(figw, figh_per_row) * 1.2)

    cmap_cycle = plt.get_cmap("tab10")

    for i, (name, (wave, lens, labels)) in enumerate(results.items()):
        
        try:
            zones = labels.get("zones")
            R_min = lens.zone_locations[-zones]
        except:
            R_min = -lens.R
            
        if i != n_lenses-1: 
            labels["xlabel"] = None
            
        text_scale = 1.2
            
        lens_axis =  ax[i, 0]
        lens.plot_profile(ax=lens_axis, labels=labels, R_min = R_min)
        title_fs = lens_axis.title.get_fontsize() * text_scale
        ax[i, 0].title.set_fontsize(title_fs)

        ## Lens phase plot
        phase_axis = ax[i, 1]
        lens_labels = dict(labels)
        lens_labels["xlim"] = (-lens.R/4, lens.R/4)
        lens_labels["ylim"] = None
        lens_labels["y_scale_factor"] = 1.
        lens_ax = lens.view(ax=phase_axis, labels=lens_labels, color=cmap_cycle(i%10))
        lens_ax.set(title=f"{name} Lens Phase")
        lens_ax.title.set_fontsize(title_fs)

        ## Wave intensity full view
        wave_axis = ax[i, 1]
        wave_labels = dict(labels)
        wave_labels["xlim"] = None
        wave_labels["y_scale_factor"] = 1.
        wave_labels["title"] = "Focal Intensity"
        wave_ax = wave.view(ax=wave_axis, labels=wave_labels, color=cmap_cycle(i%10))
        # wave_ax.set(title=f"{name} Focal Intensity")
        title_fs = wave_axis.title.get_fontsize() * text_scale
        wave_ax.title.set_fontsize(title_fs)

        if mark_fwhm:
            fwhm = labels.get("fwhm")
            x_scale_factor = labels.get("x_scale_factor", 1.0)
            if fwhm is not None:
                wave_axis.axhline(0.5, color="gray", lw=0.8, ls="--")
                wave_axis.axvspan(-fwhm/2 * x_scale_factor, fwhm/2 * x_scale_factor,
                                 color="crimson", alpha=0.15,
                                 label=f"FWHM={fwhm:.2e} m")
                wave_axis.legend(fontsize=8)

    fig.savefig(savepath)
    plt.close(fig)


def plot_lens_comparison_2D(results, savepath, extend=False, mark_fwhm=False):
    '''
    Plot lens phase, focal-plane intensity (log), and central line cut for an
    arbitrary set of lenses.

    `results` maps label -> (focal_wave, lens). One row per lens, three
    columns: phase, focal intensity, central cut.
    '''
    n_lenses = len(results)
    if n_lenses == 0: raise Exception("No lenses added.")

    figw, figh_per_row = 24, 5.0
    fig, ax = plt.subplots(
        nrows=n_lenses, ncols=4,
        figsize=(figw, figh_per_row * n_lenses),
        squeeze=False,
        constrained_layout=True,
    )
    title_fs = max(6, min(figw / 4, figh_per_row) * 3)

    cmap_cycle = plt.get_cmap("tab10")

    for i, (name, (wave, lens, labels)) in enumerate(results.items()):
        # prof_fig, prof_ax = plt.subplots()
        try:
            zones = labels.get("zones")
            R_min = lens.zone_locations[-zones]
        except:
            R_min = -lens.R
            
        lens.plot_profile(ax=ax[i, 0], labels=labels, R_min=R_min)
        ax[i, 0].title.set_fontsize(title_fs)
        
        ## Lens phase plot
        lens_labels = dict(labels)
        lens_labels["extent"] = [-2*lens.R, 2*lens.R, -2*lens.R, 2*lens.R]
        lens_labels["xlim"] = None
        lens_labels["ylim"] = None
    
        lens_ax = lens.view(ax=ax[i, 1], labels=lens_labels, show_cbar=True)
        lens_ax.set(title=f"{name} Lens Phase")
        lens_ax.title.set_fontsize(title_fs)

        ## Wave intensity/phase plot: zoom around focal spot
        # focal_extent = [-lens.R/2, lens.R/2, -lens.R/2, lens.R/2]
        wave_labels = dict(labels)
        wave_labels["xlim"] = None
        wave_labels["ylim"] = None
        wave_ax = wave.view(ax=ax[i, 2],
                            labels=wave_labels,
                            _3d=extend, show_cbar=True)
        wave_ax.set(title=f"{name} Focal Intensity")
        wave_ax.title.set_fontsize(title_fs)

        ## Wave intensity slice plot
        x_scale_factor = labels.get("x_scale_factor", 1.0)
        xlabel = labels.get("xlabel", "x [m]")
        yscale = labels.get("yscale", "linear")
        ylim = labels.get("ylim", None)
        
        I = wave.intensity()
        x = labels["extent"][0]
        Nx = I.shape[1]
        x = np.linspace(-x, x, Nx)
        cy = I.shape[0] // 2
        ax[i, 3].plot(x*x_scale_factor, I[cy, :], color=cmap_cycle(i % 10))
        # ax[i, 3].set(xlim=(-lens.R/2*x_scale_factor, lens.R/2*x_scale_factor))
        ax[i, 3].set(title=f"{name} Central Cut", xlabel=xlabel, ylim=ylim, ylabel="Intensity", yscale=yscale)
        ax[i, 3].title.set_fontsize(title_fs)

        if mark_fwhm:
            fwhm = labels.get("fwhm")
            if fwhm is not None:
                ax[i, 3].axhline(0.5 * I[cy, :].max(), color="gray", lw=0.8, ls="--")
                ax[i, 3].axvspan(-fwhm/2 * x_scale_factor, fwhm/2 * x_scale_factor,
                                 color="crimson", alpha=0.15,
                                 label=f"FWHM={fwhm:.2e} m")
                ax[i, 3].legend(fontsize=8)

    fig.savefig(savepath)
    plt.close(fig)


def plot_beam_comparison_1D(results, savepath, mark_fwhm=False):
    '''
    Plot focal-plane intensity for each beam. In 1D the focal intensity is
    already the line cut, so there is no separate slice panel.

    `results` maps label -> (focal_wave, lens, labels). One row per beam.
    '''
    n_beams = len(results)
    if n_beams == 0: raise Exception("No beams added.")

    figw, figh_per_row = 5, 2.0
    fig, ax = plt.subplots(
        nrows=n_beams, ncols=1,
        figsize=(figw, figh_per_row * n_beams),
        squeeze=False,
        constrained_layout=True,
    )

    cmap_cycle = plt.get_cmap("tab10")

    for i, (name, (wave, lens, labels)) in enumerate(results.items()):
        if i != n_beams-1:
            labels["xlabel"] = None

        text_scale = 1.2

        ## Wave intensity full view
        wave_axis = ax[i, 0]
        wave_labels = dict(labels)
        wave_labels["xlim"] = None
        wave_labels["y_scale_factor"] = 1.
        wave_labels["title"] = f"{name} Focal Intensity"
        wave_ax = wave.view(ax=wave_axis, labels=wave_labels, color=cmap_cycle(i%10))
        # wave_ax.set(title=f"{name} Focal Intensity")
        title_fs = wave_axis.title.get_fontsize() * text_scale
        wave_ax.title.set_fontsize(title_fs)

        if mark_fwhm:
            fwhm = labels.get("fwhm")
            x_scale_factor = labels.get("x_scale_factor", 1.0)
            if fwhm is not None:
                wave_axis.axhline(0.5, color="gray", lw=0.8, ls="--")
                wave_axis.axvspan(-fwhm/2 * x_scale_factor, fwhm/2 * x_scale_factor,
                                 color="crimson", alpha=0.15,
                                 label=f"FWHM={fwhm:.2e} m")
                wave_axis.legend(fontsize=8)

    fig.savefig(savepath)
    plt.close(fig)


def plot_beam_comparison_2D(results, savepath, extend=False, mark_fwhm=False):
    '''
    Plot focal-plane intensity and central line cut for each beam.

    `results` maps label -> (focal_wave, lens, labels). One row per beam, two
    columns: focal intensity, central cut.
    '''
    n_beams = len(results)
    if n_beams == 0: raise Exception("No beams added.")

    figw, figh_per_row = 12, 5.0
    fig, ax = plt.subplots(
        nrows=n_beams, ncols=2,
        figsize=(figw, figh_per_row * n_beams),
        squeeze=False,
        constrained_layout=True,
    )
    title_fs = max(6, min(figw / 2, figh_per_row) * 3)

    cmap_cycle = plt.get_cmap("tab10")

    for i, (name, (wave, lens, labels)) in enumerate(results.items()):
        ## Wave intensity plot: zoom around focal spot
        wave_labels = dict(labels)
        wave_labels["xlim"] = None
        wave_labels["ylim"] = None
        wave_ax = wave.view(ax=ax[i, 0],
                            labels=wave_labels,
                            _3d=extend, show_cbar=True)
        wave_ax.set(title=f"{name} Focal Intensity")
        wave_ax.title.set_fontsize(title_fs)

        ## Wave intensity slice plot
        x_scale_factor = labels.get("x_scale_factor", 1.0)
        xlabel = labels.get("xlabel", "x [m]")
        yscale = labels.get("yscale", "linear")
        ylim = labels.get("ylim", None)
        
        I = wave.intensity()
        x = labels["extent"][0]
        Nx = I.shape[1]
        x = np.linspace(-x, x, Nx)
        cy = I.shape[0] // 2
        ax[i, 1].plot(x*x_scale_factor, I[cy, :], color=cmap_cycle(i % 10))
        # ax[i, 1].set(xlim=(-lens.R/2*x_scale_factor, lens.R/2*x_scale_factor))
        ax[i, 1].set(title=f"{name} Central Cut", xlabel=xlabel, ylim=ylim, ylabel="Intensity", yscale=yscale)
        ax[i, 1].title.set_fontsize(title_fs)

        if mark_fwhm:
            fwhm = labels.get("fwhm")
            if fwhm is not None:
                ax[i, 1].axhline(0.5 * I[cy, :].max(), color="gray", lw=0.8, ls="--")
                ax[i, 1].axvspan(-fwhm/2 * x_scale_factor, fwhm/2 * x_scale_factor,
                                 color="crimson", alpha=0.15,
                                 label=f"FWHM={fwhm:.2e} m")
                ax[i, 1].legend(fontsize=8)

    fig.savefig(savepath)
    plt.close(fig)

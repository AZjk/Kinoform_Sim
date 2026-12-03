"""Send a beam through a lens to its focal plane and measure the focus.

These are the building blocks every study uses:

    grid   = GridSpec(Lx=3e-4, Lz=10000, N=150_000)
    design = LensDesign("kinoform", f=0.1, R=1e-4, energy=8e3)
    sim    = grid.build()
    lens   = design.build(sim, errors=[(random_etch, {"max_err": 5e-9})])
    wave, P_in = focus(lens, AngularSpectrum(sim), design.energy)
    metrics = collect_metrics(P_in, wave, lens, "Kinoform")
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..optics import (AngularSpectrum, ConstantBeam, GaussianBeam, LensDesign,
                      PolychromaticWaveform, Propagator, SimulationObject, ThinLens)
from .metrics import FWHM, focal_efficiency, focal_power, max_intensity, mean_intensity, total_power

__all__ = ["GridSpec", "make_beam", "illuminate", "focus", "airy_radius", "collect_metrics",
           "print_comparison", "FocalWindow", "focal_window"]


@dataclass(frozen=True)
class GridSpec:
    """Size and resolution of the simulation box.

    Lx, Lz:    transverse width and length of the box [m]
    N:         grid points per transverse axis
    dim:       1 (slit geometry) or 2 (full transverse plane, Ly = Lx)
    precision: "single" or "double"
    """
    Lx: float
    Lz: float
    N: int
    dim: int = 1
    precision: str = "double"

    def __post_init__(self):
        if self.dim not in (1, 2):
            raise ValueError("dim must be 1 or 2")

    @property
    def Ly(self):
        return self.Lx if self.dim == 2 else None

    def replace(self, **changes):
        return replace(self, **changes)

    def build(self) -> SimulationObject:
        """A fresh simulation box. Objects register themselves on it, so build one per run."""
        return SimulationObject(Lx=self.Lx, Nx=self.N, Lz=self.Lz, Ly=self.Ly, Ny=self.N,
                                precision=self.precision)


def make_beam(simulation: SimulationObject, energy, w0=None, energies=None, weights=None):
    """Incident beam at z=0.

    A plane wave by default, a Gaussian beam when a waist `w0` [m] is given.
    Passing `energies` (with `weights`) gives an incoherent polychromatic beam instead
    of a monochromatic one at `energy` [eV].
    """
    waveform_cls = ConstantBeam if w0 is None else GaussianBeam
    if energies is None or np.size(energies) == 0:
        return waveform_cls(energy, simulation, 0, w0=w0)
    return PolychromaticWaveform(energies, weights, waveform_cls, simulation, 0, w0=w0)


def check_sampling(wave, lens: ThinLens):
    """Warn when the grid is too coarse for the lens: the shortest wavelength is the most demanding."""
    simulation = lens.simulation
    f_s = np.min(wave.wavelength) * np.abs(lens.f) / (2 * lens.R)
    if simulation.Lx / simulation.Nx >= f_s:
        print(f"[WARNING: under-sampled (dx={simulation.Lx/simulation.Nx:.3e} >= f_s={f_s:.3e})")


def illuminate(lens: ThinLens, energy, w0=None, energies=None, weights=None, dispersive=True):
    """Send one beam through `lens` and return ``(wave, incident_power)`` just behind it.

    The incident power is taken after the lens aperture but before its phase.
    With `dispersive` the lens uses the refractive index of its material at each beam
    energy, so one lens can be reused for several beams; a polychromatic beam needs it.
    """
    source = make_beam(lens.simulation, energy, w0=w0, energies=energies, weights=weights)
    if dispersive or np.ndim(source.wavelength) > 0:
        lens.init_refractive_index(source)

    check_sampling(source, lens)

    # snapshot incident wave (after aperture mask but before phase) for power_in
    source.filter(lens)
    incident_power = total_power(source)

    lens.transform(source)
    return source, incident_power


def focus(lens: ThinLens, propagator: Propagator, energy, w0=None, energies=None, weights=None,
          dispersive=True):
    """Send one beam through `lens`, propagate to its focal plane, return ``(focal_wave, incident_power)``.

    See :func:`illuminate` for the arguments.
    """
    source, incident_power = illuminate(lens, energy, w0=w0, energies=energies, weights=weights,
                                        dispersive=dispersive)
    source.propagate(lens.f, propagator)
    return source, incident_power


def airy_radius(wavelength, lens: ThinLens):
    """Radius of the first Airy minimum for the lens aperture [m]."""
    return 1.22 * wavelength * lens.f / (2 * lens.R)


def collect_metrics(P_in, focal_wave, lens: ThinLens, label, wavelength=None):
    """Focal-plane figures of merit as a dict.

    `wavelength` sets the Airy radius the focal power is integrated over. It defaults to
    the beam wavelength; pass the design wavelength for a polychromatic beam.
    """
    if wavelength is None:
        wavelength = focal_wave.wavelength
    radius = airy_radius(wavelength, lens)
    return {
        "label": label,
        "fwhm": FWHM(focal_wave),
        "I_max": max_intensity(focal_wave),
        "I_avg": mean_intensity(focal_wave),
        "P_focal": focal_power(focal_wave, radius=radius),
        "P_in": P_in,
        "eff": focal_efficiency(P_in, focal_wave, radius=radius),
    }


def print_comparison(metrics_list: list[dict]):
    """Print one column of metrics per entry."""
    keys = metrics_list[0].keys()
    header = f"{'Metric':<25}" + "".join(f"{m['label']:>20}" for m in metrics_list)
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for k in keys:
        row = f"{k:<25}"
        for m in metrics_list:
            v = m[k]
            row += f"{v:>20.6e}" if isinstance(v, (int, float, np.floating)) else f"{str(v):>20}"
        print(row)
    print("=" * len(header))


@dataclass(frozen=True)
class FocalWindow:
    """Zoomed output window around the focus, sized from an ideal reference focus."""
    Rx: float
    Ry: float
    Lx: float
    Ly: float | None
    reference: dict

    @property
    def extent(self):
        if self.Ly is None:
            return [-self.Lx / 2, self.Lx / 2]
        return [-self.Lx / 2, self.Lx / 2, -self.Ly / 2, self.Ly / 2]


def focal_window(design: LensDesign, grid: GridSpec, w0=None, widths=10) -> FocalWindow:
    """Focus an ideal kinoform of the same prescription and return a window `widths` FWHM wide.

    The window sets the magnification for :class:`ScaledAngularSpectrum`, so that every
    lens in a comparison is sampled on the same zoomed grid.
    """
    simulation = grid.build()
    lens = design.replace(kind="kinoform", options={}).build(simulation)
    wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, w0=w0)
    reference = collect_metrics(P_in, wave, lens, "reference", design.wavelength)

    fwhm = reference["fwhm"]
    if not fwhm < grid.Lx:  # also catches nan
        raise ValueError(f"Reference focus has no usable FWHM ({fwhm}); refine the grid.")

    Lx_zoom = min(fwhm * widths, grid.Lx)  # coarse grids can widen the spot past the box
    Rx = Lx_zoom / grid.Lx
    if grid.dim == 2:
        return FocalWindow(Rx=Rx, Ry=Rx, Lx=Lx_zoom, Ly=Lx_zoom, reference=reference)
    return FocalWindow(Rx=Rx, Ry=1.0, Lx=Lx_zoom, Ly=None, reference=reference)

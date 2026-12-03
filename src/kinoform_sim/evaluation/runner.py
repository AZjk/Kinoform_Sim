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
                      PolychromaticWaveform, Propagator, SimulationObject, ThinLens, multislice,
                      projected_thickness)
from .metrics import (FWHM, focal_efficiency, focal_power, full_width_half_maximum, max_intensity,
                      mean_intensity, total_power)

__all__ = ["GridSpec", "make_beam", "illuminate", "focus", "image_distance", "airy_radius", "collect_metrics",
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


def _transverse(beam):
    """x and r^2 on the grid of `beam` [m, m^2]."""
    if beam.simulation.dim == 1:
        x = np.asarray(beam.grid, dtype=np.float64)
        return x, x**2
    X, Y = (np.asarray(g, dtype=np.float64) for g in beam.grid)
    return X, X**2 + Y**2


def make_beam(simulation: SimulationObject, energy, w0=None, energies=None, weights=None,
              source_distance=None, angles=None, angle_weights=None):
    """Incident beam at z=0.

    A plane wave by default, a Gaussian beam when a waist `w0` [m] is given.
    Passing `energies` (with `weights`) gives an incoherent polychromatic beam instead
    of a monochromatic one at `energy` [eV].

    Two things make the beam divergent:

    - `source_distance` [m]: the beam comes from a point source this far upstream, so
      its wavefront is a sphere of that radius instead of a plane (still coherent).
    - `angles` [rad] with `angle_weights`: an incoherent set of beams travelling at
      these angles to the optical axis (in x), as from an extended source. The
      intensities add; it uses the same field stack as a polychromatic beam, so it
      cannot be combined with `energies`.
    """
    waveform_cls = ConstantBeam if w0 is None else GaussianBeam
    has_angles = angles is not None and np.size(angles) > 0
    if has_angles:
        if energies is not None and np.size(energies) > 0:
            raise ValueError("give either energies or angles, not both")
        angles = np.atleast_1d(np.asarray(angles, dtype=float))
        if angle_weights is None:
            angle_weights = np.ones(angles.size)
        energies, weights = np.full(angles.size, float(energy)), angle_weights

    if energies is None or np.size(energies) == 0:
        beam = waveform_cls(energy, simulation, 0, w0=w0)
    else:
        beam = PolychromaticWaveform(energies, weights, waveform_cls, simulation, 0, w0=w0)

    if source_distance is None and not has_angles:
        return beam

    x, r2 = _transverse(beam)
    stacked = np.ndim(beam.wavelength) > 0
    for i, wavelength in enumerate(np.ravel(beam.wavelength)):
        k = 2 * np.pi / wavelength
        phase = np.zeros_like(x)
        if source_distance is not None:
            p = float(source_distance)
            phase += k * r2 / (np.sqrt(p**2 + r2) + p)      # k (sqrt(p^2 + r^2) - p), without cancellation
        if has_angles:
            phase += k * np.sin(angles[i]) * x
        factor = np.exp(1j * phase).astype(simulation.complex_dtype)
        if stacked:
            beam.field[i] *= factor
        else:
            beam.field = beam.field * factor
    return beam


def image_distance(f, source_distance=None):
    """Where a thin lens of focal length `f` focuses a source `source_distance` upstream [m]."""
    if source_distance is None or not np.isfinite(source_distance):
        return float(f)
    if source_distance <= f:
        raise ValueError("the source must be further from the lens than its focal length")
    return float(f * source_distance / (source_distance - f))


def check_sampling(wave, lens: ThinLens):
    """Warn when the grid is too coarse for the lens: the shortest wavelength is the most demanding."""
    simulation = lens.simulation
    f_s = np.min(wave.wavelength) * np.abs(lens.f) / (2 * lens.R)
    if simulation.Lx / simulation.Nx >= f_s:
        print(f"[WARNING: under-sampled (dx={simulation.Lx/simulation.Nx:.3e} >= f_s={f_s:.3e})")


def _transform_tilted(lens: ThinLens, wave, tilt, flat_side, pivot, depth_step):
    """Thin-lens (projection) model of a tilted lens: phase screen of the thickness along the beam."""
    profile = lens.profile
    lens.profile = projected_thickness(lens, tilt, slice_thickness=depth_step, flat_side=flat_side, pivot=pivot)
    lens._transmittance_initialized = False
    try:
        lens.transform(wave)
    finally:
        lens.profile = profile
        lens._transmittance_initialized = False


def illuminate(lens: ThinLens, energy, w0=None, energies=None, weights=None, dispersive=True,
               slice_thickness=None, flat_side="upstream", tilt=0.0, pivot=0.5, depth_step=1e-7,
               source_distance=None, angles=None, angle_weights=None):
    """Send one beam through `lens` and return ``(wave, incident_power)`` just behind it.

    The incident power is taken after the lens aperture but before its phase.
    With `dispersive` the lens uses the refractive index of its material at each beam
    energy, so one lens can be reused for several beams; a polychromatic beam needs it.

    By default the lens is a thin phase screen and the wave stays on the lens plane.
    With `slice_thickness` [m] the wave is carried through the full thickness of the
    lens instead (:func:`~kinoform_sim.optics.multislice.multislice`) and ends on its
    exit plane, ``wave.z`` further downstream by the lens thickness.

    `tilt` [rad] rotates the lens in the focusing plane, so that its optical axis is not
    parallel to the beam. The multislice model follows the wave through the tilted
    structure; the thin-lens model uses the thickness projected along the beam
    (:func:`~kinoform_sim.optics.multislice.projected_thickness`, evaluated in depth
    steps of `depth_step` [m]). `pivot` is the depth the lens rotates about, as a
    fraction of its thickness.
    `source_distance`, `angles` and `angle_weights` make the beam divergent, see
    :func:`make_beam`.
    """
    source = make_beam(lens.simulation, energy, w0=w0, energies=energies, weights=weights,
                       source_distance=source_distance, angles=angles, angle_weights=angle_weights)
    if dispersive or np.ndim(source.wavelength) > 0:
        lens.init_refractive_index(source)

    check_sampling(source, lens)

    # snapshot incident wave (after aperture mask but before phase) for power_in
    source.filter(lens)
    incident_power = total_power(source)

    if slice_thickness is not None:
        multislice(lens, source, slice_thickness=slice_thickness, flat_side=flat_side, tilt=tilt, pivot=pivot)
    elif tilt:
        _transform_tilted(lens, source, tilt, flat_side, pivot, depth_step)
    else:
        lens.transform(source)
    return source, incident_power


def focus(lens: ThinLens, propagator: Propagator, energy, w0=None, energies=None, weights=None,
          dispersive=True, slice_thickness=None, flat_side="upstream", distance=None, **beam):
    """Send one beam through `lens`, propagate to its focal plane, return ``(focal_wave, incident_power)``.

    The focal plane is a distance f behind the entrance plane of the lens; `distance`
    [m] selects another plane. See :func:`illuminate` for the other arguments
    (`tilt`, `pivot`, `depth_step`, `source_distance`, `angles`, `angle_weights` are passed on to it).
    """
    source, incident_power = illuminate(lens, energy, w0=w0, energies=energies, weights=weights,
                                        dispersive=dispersive, slice_thickness=slice_thickness,
                                        flat_side=flat_side, **beam)
    travelled = source.z - lens.z          # 0 for a thin lens, the lens thickness otherwise
    distance = lens.f if distance is None else distance
    source.propagate(distance - travelled if travelled else distance, propagator)
    return source, incident_power


def airy_radius(wavelength, lens: ThinLens):
    """Radius of the first Airy minimum for the lens aperture [m]."""
    return 1.22 * wavelength * lens.f / (2 * lens.R)


def collect_metrics(P_in, focal_wave, lens: ThinLens, label, wavelength=None, full_width=False):
    """Focal-plane figures of merit as a dict.

    `wavelength` sets the Airy radius the focal power is integrated over. It defaults to
    the beam wavelength; pass the design wavelength for a polychromatic beam.
    By default "fwhm" is twice the half width on one side of the peak, which assumes a
    symmetric focus; `full_width` measures both sides, as a lopsided focus needs.
    """
    if wavelength is None:
        wavelength = focal_wave.wavelength
    radius = airy_radius(wavelength, lens)
    return {
        "label": label,
        "fwhm": full_width_half_maximum(focal_wave) if full_width else FWHM(focal_wave),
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

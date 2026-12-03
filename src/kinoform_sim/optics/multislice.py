"""Thick-lens model: send a wave through the full thickness of a lens, slice by slice.

:meth:`ThinLens.transform` collapses the lens onto one plane and multiplies the wave by
``exp(i k (n-1) t(x))``, which assumes that the wave does not spread sideways while it
is inside the lens. That holds when the structure is thin compared with ``d^2 / lambda``
for its smallest lateral feature ``d``. :func:`multislice` drops the assumption: the
lens is cut into slices along the optical axis, and the wave alternately picks up the
phase and absorption of one slice and diffracts through it (the split-step beam
propagation method). Comparing the two shows where the thin-lens model can be trusted.

A lens whose optical axis is not parallel to the beam is handled in the frame of the
beam: the beam still travels along z and the lens is rotated by `tilt`. For the small
angles of interest a rotation is a shear, so the material of the slice at depth z is
displaced sideways by ``(z - z_pivot) tan(tilt)``, where the pivot is a depth inside
the lens (its middle by default). Moving the pivot only moves the whole lens sideways.
Terms of second order in the tilt are dropped. :func:`projected_thickness` adds the
sheared slices up into the thickness a straight ray crosses, which is the thin-lens
(projection) model of the tilted lens; :func:`multislice` propagates through them.
"""
import numpy as np
import scipy.constants as const
import pyfftw.interfaces.scipy_fft as fft_lib

from .. import backend
from .base import ThinLens, Waveform

__all__ = ["multislice", "lens_thickness", "projected_thickness"]

FLAT_SIDES = ("upstream", "downstream")


def lens_thickness(lens: ThinLens) -> float:
    """Largest material thickness of the lens along the optical axis [m]."""
    return float(np.max(np.asarray(lens.profile, dtype=np.float64)))


def _array_module():
    """NumPy, or CuPy when the GPU backend is selected (see :mod:`kinoform_sim.backend`)."""
    if backend.gpu_enabled():
        import cupy
        return cupy
    return np


def _to_host(array):
    return array.get() if hasattr(array, "get") else array


def _vacuum_step(simulation, wavelength, dz, xp=np):
    """Angular-spectrum transfer function of a vacuum step dz, in FFT ordering.

    The carrier ``exp(i k dz)`` is left out: it is a constant phase, and removing it
    keeps the exponent small enough for double precision.
    """
    K = 2 * const.pi / wavelength
    kx = 2 * const.pi * xp.fft.fftfreq(simulation.Nx, simulation.dx)
    k_perp2 = kx**2
    if simulation.dim == 2:
        ky = 2 * const.pi * xp.fft.fftfreq(simulation.Ny, simulation.dy)
        kx, ky = xp.meshgrid(kx, ky)
        k_perp2 = kx**2 + ky**2
    propagating = k_perp2 <= K**2
    kz = xp.sqrt(xp.where(propagating, K**2 - k_perp2, 0.0))
    return xp.where(propagating, xp.exp(1j * (kz - K) * dz), 0.0)


def _slices(lens: ThinLens, slice_thickness, flat_side, tilt, pivot=0.5, xp=np):
    """Yield the material thickness [m] inside each slice, upstream slice first.

    Returns ``(T, dz, generator)``. With `tilt` the slices are displaced sideways, see
    the module docstring; `pivot` is the depth the lens rotates about, as a fraction of
    its thickness (0 = entrance plane, 1 = exit plane). The slices are arrays of the
    array module `xp`.
    """
    if flat_side not in FLAT_SIDES:
        raise ValueError(f"flat_side must be one of {FLAT_SIDES}")
    if tilt and lens.simulation.dim != 1:
        raise NotImplementedError("a tilted lens is implemented for 1-D simulations only")
    profile = xp.asarray(np.asarray(lens.profile, dtype=np.float64))
    T = float(profile.max())
    n_slices = max(1, int(np.ceil(T / slice_thickness - 1e-9))) if T > 0 else 0
    dz = T / n_slices if n_slices else 0.0
    slope = np.tan(tilt) if tilt else 0.0
    x = xp.asarray(np.asarray(lens.grid, dtype=np.float64)) if slope else None

    def generate():
        for j in range(n_slices):
            slice_bottom = j * dz if flat_side == "upstream" else T - (j + 1) * dz
            material = xp.clip(profile - slice_bottom, 0.0, dz)    # thickness of material in this slice
            if slope:
                shift = ((j + 0.5) * dz - pivot * T) * slope
                material = xp.interp(x - shift, x, material, left=0.0, right=0.0)
            yield material

    return T, dz, generate()


def projected_thickness(lens: ThinLens, tilt=0.0, slice_thickness=1e-7, flat_side="upstream",
                        pivot=0.5) -> np.ndarray:
    """Material thickness [m] crossed by a straight ray along z through a lens tilted by `tilt` [rad].

    With ``tilt=0`` this is the lens profile itself. Used as the profile of a thin
    lens, it gives the projection model of the tilted lens: the tilt changes the
    thickness each ray sees, but the wave still does not spread inside the lens.
    """
    xp = _array_module()
    T, _, slices = _slices(lens, slice_thickness, flat_side, tilt, pivot, xp)
    total = xp.zeros(np.shape(lens.profile), dtype=np.float64)
    for material in slices:
        total += material
    return _to_host(total)


def multislice(lens: ThinLens, wave: Waveform, slice_thickness=1e-7, flat_side="upstream", tilt=0.0,
               pivot=0.5) -> float:
    """Propagate `wave` through `lens` slice by slice; return the lens thickness T [m].

    The wave must sit on the entrance plane of the lens. Afterwards it is on the exit
    plane, ``wave.z`` having advanced by T.

    args
    - slice_thickness: upper limit of the slice thickness [m]; T is divided into equal
                       slices no thicker than this.
    - flat_side:       "upstream": the flat (substrate) side faces the beam and the
                       material fills z in [0, t(x)]. "downstream": the relief faces
                       the beam and the material fills z in [T - t(x), T].
    - tilt:            angle [rad] between the optical axis of the lens and the beam,
                       in the focusing plane (1-D simulations). The beam stays along z,
                       so the focus stays near the axis of the grid.
    - pivot:           depth the lens rotates about, as a fraction of its thickness
                       (0 = entrance plane, 0.5 = middle, 1 = exit plane).

    Each slice holds the amount of material that the profile t(x) puts inside it, so
    the phase summed over the slices is exactly the thin-lens phase; only the
    diffraction between the slices is new. The splitting is symmetric (half a vacuum
    step, then phase and full steps, then half a step), which makes the error second
    order in the slice thickness.
    """
    if np.ndim(wave.wavelength) > 0:
        raise NotImplementedError("multislice takes a monochromatic wave")
    simulation = lens.simulation
    xp = _array_module()
    if xp is np:
        forward, inverse = (fft_lib.fft, fft_lib.ifft) if simulation.dim == 1 else (fft_lib.fft2, fft_lib.ifft2)
        fft, ifft = (lambda a: forward(a, workers=-1)), (lambda a: inverse(a, workers=-1))
    else:
        fft, ifft = (xp.fft.fft, xp.fft.ifft) if simulation.dim == 1 else (xp.fft.fft2, xp.fft.ifft2)

    T, dz, slices = _slices(lens, slice_thickness, flat_side, tilt, pivot, xp)
    field = np.asarray(wave.field, dtype=np.complex128) * lens.aperture_field
    if T <= 0:
        wave.field = field.astype(simulation.complex_dtype)
        return 0.0
    field = xp.asarray(field)

    n_slices = int(round(T / dz))
    phase_per_metre = 1j * (2 * const.pi / wave.wavelength) * (complex(lens.n) - 1.0)
    full_step = _vacuum_step(simulation, wave.wavelength, dz, xp)
    half_step = _vacuum_step(simulation, wave.wavelength, dz / 2, xp)

    field = ifft(fft(field) * half_step)
    for j, material in enumerate(slices):
        field = field * xp.exp(phase_per_metre * material)
        step = full_step if j < n_slices - 1 else half_step
        field = ifft(fft(field) * step)

    wave.field = _to_host(field).astype(simulation.complex_dtype)
    wave.z += T
    return T

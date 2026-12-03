"""CuPy versions of the propagation kernels (see :mod:`kinoform_sim.backend`).

Each function mirrors its NumPy counterpart in :mod:`~kinoform_sim.optics.propagators`
line by line: same grids, same transfer function, same masks. Arrays come in and go out
as NumPy arrays; everything in between stays on the device.

The scaled angular spectrum method ends with a sum over the spectrum evaluated on a
zoomed, but still uniform, output grid. The CPU does it with a non-uniform FFT; here it
is a chirp-z transform (Bluestein), which computes the same sum exactly with three
ordinary FFTs per axis and needs nothing beyond CuPy.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.constants as const

__all__ = ["angular_spectrum_method", "scaled_angular_spectrum_method", "chirp_z"]


def _cp():
    import cupy
    return cupy


def angular_spectrum_method(U, wavelength, simulation, dz, n=1.):
    """GPU version of :func:`kinoform_sim.optics.propagators.angular_spectrum_method`."""
    cp = _cp()
    U = cp.asarray(U, dtype=simulation.complex_dtype)
    dim = simulation.dim
    Lx, Ly = simulation.Lx, simulation.Ly
    Nx, Ny = simulation.Nx, simulation.Ny
    dx, dy = simulation.dx, simulation.dy

    U0 = cp.fft.fftshift(U)
    A0 = cp.fft.fft(U0) if dim == 1 else cp.fft.fft2(U0)
    K = 2*const.pi*n/wavelength
    kx_max = 2*const.pi * 1.0/(np.sqrt((2*dz/Lx)**2+1)*wavelength)
    # kz*dz ~ 1e10 rad at X-ray energies: float64 throughout, and the terms are subtracted
    # in the same order as on the CPU so that the two round alike
    if dim == 1:
        kx = 2*const.pi*cp.fft.fftfreq(Nx, dx)
        kz = cp.sqrt((K**2 - kx**2).astype(cp.complex128))
        K_c = kx**2
        band_mask = cp.abs(kx) <= kx_max
    else:
        kx = 2*const.pi*cp.fft.fftfreq(Nx, dx)
        ky = 2*const.pi*cp.fft.fftfreq(Ny, dy)
        kx, ky = cp.meshgrid(kx, ky)
        kz = cp.sqrt((K**2 - kx**2 - ky**2).astype(cp.complex128))
        K_c = kx**2 + ky**2
        ky_max = 2*const.pi * 1.0/(np.sqrt((2*dz/Ly)**2+1)*wavelength)
        band_mask = cp.abs(kx) <= kx_max
        band_mask &= cp.abs(ky) <= ky_max

    H = cp.exp(1j*kz*dz)
    H[K_c > K**2] = 0       # evanescent waves filtered out
    H[~band_mask] = 0       # aliasing removed
    H = H.astype(simulation.complex_dtype)

    Uz = cp.fft.ifft(A0 * H) if dim == 1 else cp.fft.ifft2(A0 * H)
    return cp.asnumpy(cp.fft.ifftshift(Uz))


@functools.lru_cache(maxsize=16)
def _chirps(N, R, device):
    """Chirp factors and transformed kernel of the chirp-z transform of length N and ratio R (on `device`)."""
    cp = _cp()
    from cupyx.scipy.fft import next_fast_len

    L = int(next_fast_len(2*N - 1))
    centre = N // 2
    scale = const.pi * R / N                             # alpha / 2, with alpha = 2 pi R / N
    q = cp.arange(N, dtype=cp.float64) - centre
    chirp = cp.exp(1j * scale * q**2)                    # q^2 < 2^53: exact in float64

    d = cp.arange(-(N - 1), N, dtype=cp.float64)         # m - j
    kernel = cp.zeros(L, dtype=cp.complex128)
    kernel[(cp.arange(-(N - 1), N) % L)] = cp.exp(-1j * scale * d**2)
    return chirp, cp.fft.fft(kernel), L


def chirp_z(a, R, axis=-1):
    """``y[m] = sum_j a[j] exp(2 pi i R (m - c)(j - c) / N)`` along `axis`, with c = N // 2 (CuPy arrays).

    This is the inverse discrete Fourier transform of a centred spectrum, evaluated on an
    output grid that is R times finer than the natural one: R = 1 gives the ordinary
    (unnormalised) inverse transform, R < 1 zooms in on the centre. Bluestein's identity
    ``(m-c)(j-c) = ((m-c)^2 + (j-c)^2 - (m-j)^2) / 2`` turns the sum into a convolution.
    The work is done in double precision whatever the precision of `a`.
    """
    cp = _cp()
    a = cp.moveaxis(cp.asarray(a, dtype=cp.complex128), axis, -1)
    N = a.shape[-1]
    chirp, kernel_hat, L = _chirps(N, float(R), cp.cuda.Device().id)
    spectrum = cp.fft.fft(a * chirp, n=L, axis=-1)
    y = cp.fft.ifft(spectrum * kernel_hat, axis=-1)[..., :N] * chirp
    return cp.moveaxis(y, -1, axis)


def scaled_angular_spectrum_method(U, wavelength, simulation, dz, n=1., Rx=1., Ry=1.):
    """GPU version of :func:`kinoform_sim.optics.propagators.scaled_angular_spectrum_method`."""
    cp = _cp()
    U = cp.asarray(U, dtype=simulation.complex_dtype)
    dim = simulation.dim
    Lx, Ly = simulation.Lx, simulation.Ly
    Nx, Ny = simulation.Nx, simulation.Ny
    dx, dy = simulation.dx, simulation.dy

    assert Rx <= 1 and Ry <= 1  # zoom in condition

    U0 = cp.fft.ifftshift(U)
    K = 2*const.pi*n/wavelength
    kx_max = 2*const.pi * 1.0/(np.sqrt((2*dz/Lx)**2+1)*wavelength)
    if dim == 1:
        phi_c = np.abs(Lx-Rx*Lx)/2                       # centre shift correction
        kx = 2*const.pi * (cp.arange(Nx) - Nx//2) / (Nx*dx)
        kz = cp.sqrt((K**2 - kx**2 - (2*const.pi)**2*phi_c).astype(cp.complex128))
        K_c = kx**2
        band_mask = cp.abs(kx) <= kx_max
        A0 = cp.fft.ifftshift(cp.fft.fft(U0))
    else:
        phi_c = np.abs(Lx-Rx*Lx)/2 + np.abs(Ly-Ry*Ly)/2
        kx = 2*const.pi * (cp.arange(Nx) - Nx//2) / (Nx*dx)
        ky = 2*const.pi * (cp.arange(Ny) - Ny//2) / (Ny*dy)
        kx, ky = cp.meshgrid(kx, ky)
        kz = cp.sqrt((K**2 - kx**2 - ky**2 - (2*const.pi)**2*phi_c).astype(cp.complex128))
        K_c = kx**2 + ky**2
        ky_max = 2*const.pi * 1.0/(np.sqrt((2*dz/Ly)**2+1)*wavelength)
        band_mask = cp.abs(kx) <= kx_max
        band_mask &= cp.abs(ky) <= ky_max
        A0 = cp.fft.ifftshift(cp.fft.fft2(U0))

    H = cp.exp(1j*kz*dz)
    H[K_c > K**2] = 0
    H[~band_mask] = 0
    Az = A0 * H.astype(simulation.complex_dtype)

    # the spectrum is centred (mode j - N//2 at index j), which is what chirp_z expects
    if dim == 1:
        Uz = chirp_z(Az, Rx) / Nx
    else:
        Uz = chirp_z(chirp_z(Az, Rx, axis=1), Ry, axis=0) / (Nx * Ny)
    return cp.asnumpy(Uz.astype(simulation.complex_dtype))

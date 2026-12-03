"""Where the heavy array work runs: NumPy on the CPU (default) or CuPy on a CUDA GPU.

    from kinoform_sim import backend
    backend.set_backend("cupy")            # or: KINOFORM_SIM_BACKEND=cupy, or --backend cupy on a study
    with backend.use_backend("cupy", device=1):
        ...

Only the kernels that dominate the run time are moved to the GPU: free-space
propagation (:func:`~kinoform_sim.optics.propagators.angular_spectrum_method` and
:func:`~kinoform_sim.optics.propagators.scaled_angular_spectrum_method`) and the walk
through a thick lens (:func:`~kinoform_sim.optics.multislice.multislice`,
:func:`~kinoform_sim.optics.multislice.projected_thickness`). Each takes NumPy arrays,
does its work on the device and returns NumPy arrays, so lenses, error models, metrics
and plots are the same code on either backend.

The GPU results agree with the CPU ones to rounding (about 1e-12 relative) for the
angular spectrum method and for multislice. The scaled angular spectrum method differs
by the tolerance of the CPU's non-uniform FFT (1e-8), because the GPU evaluates the
same sum exactly with a chirp-z transform.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

__all__ = ["BACKENDS", "set_backend", "get_backend", "get_device", "gpu_enabled", "use_backend",
           "gpu_available", "describe"]

BACKENDS = ("numpy", "cupy")

_state = {"name": "numpy", "device": 0}


def _cupy():
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError(
            "the cupy backend needs CuPy, which is not installed. Install the wheel that matches "
            "your CUDA version, e.g. `pip install cupy-cuda12x` or `pip install cupy-cuda13x`."
        ) from error
    return cupy


def gpu_available() -> bool:
    """True if CuPy is installed and sees at least one CUDA device."""
    try:
        return _cupy().cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def set_backend(name: str = "numpy", device: int | None = None):
    """Choose where the propagation kernels run: "numpy" (CPU) or "cupy" (CUDA GPU `device`)."""
    name = str(name).lower()
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {name!r}")
    if name == "cupy":
        cupy = _cupy()
        try:
            count = cupy.cuda.runtime.getDeviceCount()
        except Exception as error:
            raise RuntimeError(f"CuPy is installed but cannot reach a CUDA device: {error}") from error
        device = _state["device"] if device is None else int(device)
        if not 0 <= device < count:
            raise ValueError(f"CUDA device {device} does not exist; this machine has {count}")
        cupy.cuda.Device(device).use()
        _state["device"] = device
    _state["name"] = name


def get_backend() -> str:
    return _state["name"]


def get_device() -> int:
    """Index of the CUDA device the cupy backend uses."""
    return _state["device"]


def gpu_enabled() -> bool:
    return _state["name"] == "cupy"


@contextmanager
def use_backend(name: str, device: int | None = None):
    """Switch backend inside a ``with`` block and restore the previous one afterwards."""
    previous = dict(_state)
    set_backend(name, device)
    try:
        yield
    finally:
        set_backend(previous["name"], previous["device"] if previous["name"] == "cupy" else None)
        _state["device"] = previous["device"]


def describe() -> str:
    """One line naming the backend, for logs."""
    if not gpu_enabled():
        return "numpy (CPU)"
    cupy = _cupy()
    try:
        properties = cupy.cuda.runtime.getDeviceProperties(_state["device"])
        name = properties["name"].decode() if isinstance(properties["name"], bytes) else str(properties["name"])
    except Exception:
        name = "CUDA device"
    return f"cupy {cupy.__version__} on GPU {_state['device']} ({name})"


_requested = os.environ.get("KINOFORM_SIM_BACKEND", "").strip()
if _requested:
    set_backend(_requested, int(os.environ.get("KINOFORM_SIM_DEVICE", "0")))

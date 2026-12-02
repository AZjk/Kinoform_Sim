"""A lens design: what the lens is, independent of the grid it is simulated on.

A :class:`LensDesign` holds the optical prescription (type, focal length, aperture,
design energy, material). Call :meth:`LensDesign.build` to place it on a
:class:`~kinoform_sim.optics.base.SimulationObject`, optionally with fabrication errors.

    design = LensDesign("kinoform", f=0.1, R=1e-4, energy=8e3)
    lens = design.build(simulation, errors=[(random_etch, {"max_err": 5e-9, "seed": 42})])
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import scipy.constants as const
import xraylib as xrl

from ..base import SimulationObject, ThinLens
from .fzp import FZP
from .kinoform import Kinoform
from .refractive import XrayParabolicLens

#: name -> lens class, for selecting a lens from a config file
LENS_TYPES = {
    "kinoform": Kinoform,
    "fzp": FZP,
    "parabolic": XrayParabolicLens,
}

# constructor options each lens type accepts beyond (f, R, n)
_LENS_OPTIONS = {
    Kinoform: ("zone_height", "full"),
    FZP: ("zone_height", "full", "p", "positive"),
    XrayParabolicLens: (),
}


def lens_class(kind):
    """Return the lens class for `kind`, which may be a name or already a class."""
    if isinstance(kind, type):
        return kind
    try:
        return LENS_TYPES[str(kind).lower()]
    except KeyError:
        raise KeyError(f"Unknown lens type {kind!r}; available: {sorted(LENS_TYPES)}") from None


def photon_wavelength(energy):
    """Wavelength [m] of a photon of `energy` [eV]."""
    return (const.h * const.c) * (1 / const.e) / energy


def apply_errors(lens: ThinLens, errors):
    """Apply fabrication errors to `lens` in order.

    Each entry is either a callable ``error(lens)`` or a pair ``(error_model, kwargs)``.
    """
    for entry in errors or ():
        if callable(entry):
            lens.add_error(entry)
        else:
            error_model, kwargs = entry
            lens.add_error(error_model, **(kwargs or {}))
    return lens


@dataclass(frozen=True)
class LensDesign:
    """Optical prescription of a lens.

    kind:     "kinoform", "fzp", "parabolic", or a lens class
    f:        focal length [m]
    R:        aperture radius [m]
    energy:   design photon energy [eV]
    material: chemical formula understood by xraylib
    density:  material density [g/cm^3]
    options:  extra constructor arguments (Kinoform/FZP: zone_height, full; FZP: p, positive)
    label:    display name used in tables and plots
    """
    kind: str | type
    f: float
    R: float
    energy: float
    material: str = "Si"
    density: float = 2.329
    options: dict = field(default_factory=dict)
    label: str | None = None

    def __post_init__(self):
        cls = lens_class(self.kind)
        unknown = set(self.options) - set(_LENS_OPTIONS.get(cls, self.options))
        if unknown:
            raise ValueError(f"{cls.__name__} does not accept the option(s) {sorted(unknown)}")

    @property
    def lens_cls(self):
        return lens_class(self.kind)

    @property
    def name(self):
        return self.label if self.label else self.lens_cls.__name__

    @property
    def wavelength(self):
        """Design wavelength [m]."""
        return photon_wavelength(self.energy)

    def refractive_index(self, energy=None):
        """Complex refractive index of the lens material at `energy` [eV] (default: design energy)."""
        energy = self.energy if energy is None else energy
        return xrl.Refractive_Index(self.material, energy / 1000, self.density)

    def replace(self, **changes):
        """Copy of this design with some fields changed."""
        return replace(self, **changes)

    def build(self, simulation: SimulationObject, z: float = 0.0, errors=None) -> ThinLens:
        """Place the lens on `simulation` at position `z` and apply `errors` (see :func:`apply_errors`)."""
        options = {key: value for key, value in self.options.items() if value is not None}
        lens = self.lens_cls(f=self.f, R=self.R, n=self.refractive_index(), wavelength=self.wavelength,
                             simulation=simulation, z=z, material=self.material, density=self.density,
                             **options)
        return apply_errors(lens, errors)

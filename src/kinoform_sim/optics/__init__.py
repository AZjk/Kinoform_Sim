"""Core optics: the simulation grid, sources, apertures, lenses, fabrication errors and propagators."""
from .base import SimulationObject, Propagator, Waveform, Aperture, ThinLens, PRECISIONS
from .sources import WaveFunctions, GaussianBeam, ConstantBeam, PolychromaticWaveform
from .apertures import DiffractionPatterns, ApertureFunctions, SingleSlit, CircularAperture
from .propagators import (AngularSpectrum, ScaledAngularSpectrum,
                          angular_spectrum_method, scaled_angular_spectrum_method)
from .lenses import *
from .lenses import __all__ as _lenses_all
from .errors import *
from .errors import __all__ as _errors_all

__all__ = [
    "SimulationObject", "Propagator", "Waveform", "Aperture", "ThinLens", "PRECISIONS",
    "WaveFunctions", "GaussianBeam", "ConstantBeam", "PolychromaticWaveform",
    "DiffractionPatterns", "ApertureFunctions", "SingleSlit", "CircularAperture",
    "AngularSpectrum", "ScaledAngularSpectrum", "angular_spectrum_method", "scaled_angular_spectrum_method",
    *_lenses_all, *_errors_all,
]

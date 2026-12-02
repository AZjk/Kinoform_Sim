"""Kinoform: blazed diffractive lens with a sawtooth profile wrapped at 2*pi."""
import numpy as np

from ..base import SimulationObject
from .base import PhaseWrappedLens


class Kinoform(PhaseWrappedLens):
    def __init__(self, wavelength, f, R, n, simulation: SimulationObject, z, full=True, zone_height: float | None = None, **kwargs):
        self.wavelength = wavelength
        self.delta = (1.-n).real
        self.height = self.wavelength/self.delta if zone_height is None else zone_height
        self.effective_wavelength = wavelength if zone_height is None else self.delta*self.height
        
        self.zones = (np.sqrt(f**2+R**2)-f)/self.effective_wavelength
        self.full_zones = full
        if full: self.zones = int(np.ceil(self.zones))
        zone_locations = super().calc_zone_locations(self.effective_wavelength, f, np.arange(self.zones+1))
        if not full: zone_locations = np.clip(zone_locations, 0, R)
        
        self.zone_locations = zone_locations
        self.zone_left = zone_locations[:-1]
        self.zone_right = zone_locations[1:]
        self.zone_widths = super().calc_zone_widths(self.zone_left, self.zone_right)
        self.zone_heights = np.full(self.zones, self.height)
        super().__init__(f, zone_locations[-1], n, simulation, z,**kwargs)
        
        self.R = zone_locations[-1]
        self.mutated = False
        
    def copy(self, dim=None):
        return Kinoform(self.wavelength, self.f, self.R_orig, self.n, self.simulation.copy(dim=dim), self.z, 
                        full=self.full_zones, zone_height=self.height, **self.kwargs)
        
    def thickness(self, *args, **kwargs):
        ## Note: Bandwidth limited by requiring wavelength for a specific energy of x-ray
        X = args[0]
        r_squared = X**2
        t_2pi = self.height
        if self.simulation.dim == 2:
            Y = args[1]
            r_squared += Y**2
            
        t_parabolic = (np.sqrt(r_squared+self.f**2)-self.f)/self.delta
        
        return t_parabolic % t_2pi
    
    def mth_zone(self, m):
        return self.zone_locations[m]
        
    def reshape(self, zone_left, zone_right, R=None):
        self.zone_locations = np.insert(zone_right, 0, 0.)
        self.zone_left = zone_left
        self.zone_right = zone_right
        self.zone_widths = self.calc_zone_widths(zone_left, zone_right)
        
        R_new = zone_right[-1]
        if R is None: R = R_new
        super().reshape(R=R)
        self.mutated = True

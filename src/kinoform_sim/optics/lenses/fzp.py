"""Binary Fresnel zone plate."""
import numpy as np

from ..base import SimulationObject
from .base import PhaseWrappedLens


class FZP(PhaseWrappedLens):
    def __init__(self, wavelength, f, R, n, simulation: SimulationObject, z, full=True, zone_height: float | None = None, p=2, positive=True, **kwargs):
        self.wavelength = wavelength
        self.delta = (1.-n).real
        self.height = zone_height if zone_height is not None else wavelength/(p*self.delta)
        self.p = p
        self.positive = positive
        
        self.zones = (np.sqrt(f**2+R**2)-f)/(self.wavelength/p)
        # zone_locations = super().calc_zone_locations(self.wavelength/p, f, np.arange(int(np.ceil(self.zones))+1))
        self.full_zones = full
        if full: self.zones = int(np.ceil(self.zones))
    
        zone_locations = super().calc_zone_locations(self.wavelength/p, f, np.arange(self.zones+1))
        if not full: zone_locations = np.clip(zone_locations, 0, R)
        
        self.zone_locations = zone_locations
        self.zone_left = zone_locations[:-1]
        self.zone_right = zone_locations[1:]
        self.zone_widths = super().calc_zone_widths(self.zone_left, self.zone_right)
        self.zone_heights = np.full(self.zones, self.height)
        super().__init__(f, zone_locations[-1], n, simulation, z,**kwargs)
        self.mutated = False
        
    def copy(self, dim=None):
        return FZP(self.wavelength, self.f, self.R_orig, self.n, self.simulation.copy(dim=dim), self.z, 
                        full=self.full_zones, zone_height=self.height, **self.kwargs)
        
    def thickness(self, *args, **kwargs):
        X = args[0]
        r_squared = X**2
        if self.simulation.dim == 2:
            Y = args[1]
            r_squared += Y**2
            
        t_fzp = np.full(r_squared.shape, self.height)
        # indices start at 1 (between 0 and r1)
        r_z = np.clip(np.searchsorted(self.zone_locations, np.sqrt(r_squared), side="right")-1, 0, len(self.zone_locations))

        if self.positive:
            t_fzp[r_z % 2 == 0] = 0
        else:
            t_fzp[r_z % 2 == 1] = 0
            
        return t_fzp
    
    def mth_zone(self, m):
        return self.zone_locations[m]
    
    def reshape(self, zone_left, zone_right):
        self.zone_locations = np.insert(zone_right, 0, 0.)
        self.zone_left = zone_left
        self.zone_right = zone_right
        self.zone_widths = self.calc_zone_widths(zone_left, zone_right)
        
        R_new = zone_right[-1]
        super().reshape(R=R_new)
        self.mutated = True

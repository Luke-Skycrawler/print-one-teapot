"""SI parameters for lossless, homogeneous, frequency-domain acoustics.

Pressure phasors use Pa and exp(-i omega t); pressure gradients use Pa/m.
Defaults approximate dry air at 20 degrees Celsius and atmospheric pressure.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AcousticParameters:
    frequency_hz: float = 500.0
    sound_speed_m_s: float = 343.0
    density_kg_m3: float = 1.204

    def __post_init__(self):
        for name in ("frequency_hz", "sound_speed_m_s", "density_kg_m3"):
            value = getattr(self, name)
            if not np.isscalar(value) or np.iscomplexobj(value) or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and real")
            if value < 0 or (name != "frequency_hz" and value == 0):
                raise ValueError(f"{name} must be {'nonnegative' if name == 'frequency_hz' else 'positive'}")

    @property
    def omega_rad_s(self):
        return 2*np.pi*self.frequency_hz

    @property
    def wavenumber_rad_m(self):
        return self.omega_rad_s/self.sound_speed_m_s

    @property
    def wavelength_m(self):
        return self.sound_speed_m_s/self.frequency_hz if self.frequency_hz > 0 else np.inf

    def normal_velocity(self, pressure_normal_derivative):
        """Convert q=dp/dn [Pa/m] into outward particle velocity [m/s]."""
        if self.frequency_hz == 0:
            raise ValueError("harmonic particle velocity is undefined at zero frequency")
        return np.asarray(pressure_normal_derivative)/(1j*self.omega_rad_s*self.density_kg_m3)

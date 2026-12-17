"""GW170817, low-spin TaylorF2 with the Schwarzschild ISCO termination."""

import lal
import numpy as np
from bilby.gw.conversion import convert_to_lal_binary_neutron_star_parameters, convert_to_sine_gaussian_parameters
from bilby.gw.detector import get_empty_interferometer
from bilby.gw.source import _add_sine_gaussians, lal_binary_neutron_star


GLITCH_GPS = 1187008881.389
L1 = get_empty_interferometer("L1")


def isco(mass_1, mass_2):
    return 1 / (6**1.5 * np.pi * lal.MTSUN_SI * (mass_1 + mass_2))


def binary_neutron_star(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
                        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kwargs):
    """Keep the template endpoint mass dependent even with an explicit f_max."""
    kwargs["maximum_frequency"] = min(isco(mass_1, mass_2), kwargs["maximum_frequency"])
    return lal_binary_neutron_star(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2,
        tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kwargs
    )


def convert_bns_sg(parameters):
    converted, added = convert_to_lal_binary_neutron_star_parameters(parameters)
    converted, keys = convert_to_sine_gaussian_parameters(converted)
    return converted, list(added) + keys


def binary_neutron_star_sg(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
                           phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2,
                           ra, dec, geocent_time, incoherent_sine_gaussian_parameters=None, **kwargs):
    """Project a tidal inspiral and independent L1 bursts with a fixed detector clock."""
    cbc = binary_neutron_star(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kwargs
    )
    # Injection metadata describes the BNS only. The injected glitch was a BayesWave series.
    if cbc is None or not incoherent_sine_gaussian_parameters:
        return cbc
    # Bilby shifts the detector mode by the CBC arrival time. Cancel that shift
    # so the sampled offsets are relative to GLITCH_GPS in Livingston.
    dt = (GLITCH_GPS - geocent_time) - L1.time_delay_from_geocenter(ra, dec, geocent_time)
    bursts = [dict(sg, time_offset=dt + sg["time_offset"]) for sg in incoherent_sine_gaussian_parameters["L1"]]
    return _add_sine_gaussians(frequency_array, cbc, incoherent_sine_gaussian_parameters={"L1": bursts})

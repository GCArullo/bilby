import numpy as np
import pytest

from bilby.gw.conversion import convert_to_lal_binary_neutron_star_parameters
from bilby.gw.detector import InterferometerList
from bilby.gw.likelihood import HyperbolicGravitationalWaveTransient, MixedGravitationalWaveTransient
from bilby.gw.likelihood.heterodyned import _NodeWaveform
from bilby.gw.source import lal_binary_neutron_star
from bilby.gw.waveform_generator import WaveformGenerator


def test_heterodyned_hyperbolic_detector_bands():
    ifos = InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_zero_noise(sampling_frequency=4096, duration=128, start_time=1187008756)
    ifos[0].minimum_frequency = 23
    ifos[1].minimum_frequency = 30
    ifos[1].strain_data.notch_list = [(58, 62)]
    wg = WaveformGenerator(
        duration=128, sampling_frequency=4096, frequency_domain_source_model=lal_binary_neutron_star,
        parameter_conversion=convert_to_lal_binary_neutron_star_parameters,
        waveform_arguments=dict(waveform_approximant="TaylorF2", reference_frequency=100,
                                minimum_frequency=23, maximum_frequency=2048, terminate_at_isco=True,
                                pn_amplitude_order=0, pn_phase_order=7, pn_spin_order=7, pn_tidal_order=12),
    )
    kwargs = dict(interferometers=ifos, waveform_generator=wg, detector_dependent_noise=True,
                  frequency_band_edges=dict(H1=[23, 60, 120, 512, 2048], L1=[30, 40, 64, 256, 2048]),
                  infer_alpha=True, infer_delta=True)
    direct = HyperbolicGravitationalWaveTransient(**kwargs)
    fast = HyperbolicGravitationalWaveTransient(**kwargs, heterodyne=True)
    p = dict(chirp_mass=1.1975, mass_ratio=0.15, luminosity_distance=10., theta_jn=0.9, psi=0.2,
             phase=0.6, chi_1=-0.05, chi_2=0.04, lambda_1=5000, lambda_2=2000,
             geocent_time=1187008882.448, ra=3.446158789437238, dec=-0.408083882711256)
    p.update({key: i + 1. for i, key in enumerate(fast.noise_parameter_keys)})
    assert isinstance(fast._waveform_polarizations(p), _NodeWaveform)
    for proposal in (p, dict(p, chirp_mass=1.20)):
        assert fast.log_likelihood(proposal) == pytest.approx(direct.log_likelihood(proposal), abs=1e-5, rel=0)
        assert fast.log_likelihood_ratio(proposal) == pytest.approx(direct.log_likelihood_ratio(proposal), abs=1e-5, rel=0)
    assert fast._noise_log_likelihood_from_parameters(p) == pytest.approx(
        direct._noise_log_likelihood_from_parameters(p), abs=1e-6, rel=0)
    assert np.isfinite(fast.log_likelihood(p))

    # H1 now contributes an ordinary normalised Gaussian at every frequency.
    mixed_kwargs = dict(kwargs, detector_likelihoods=dict(H1="gaussian", L1="hyperbolic"),
                        frequency_band_edges=dict(L1=kwargs["frequency_band_edges"]["L1"]))
    mixed = MixedGravitationalWaveTransient(**mixed_kwargs, heterodyne=True)
    reference = MixedGravitationalWaveTransient(**mixed_kwargs)
    assert len(mixed.noise_parameter_keys) == 8
    assert all("_L1_" in key for key in mixed.noise_parameter_keys)
    assert mixed.log_likelihood(p) == pytest.approx(reference.log_likelihood(p), abs=1e-5, rel=0)

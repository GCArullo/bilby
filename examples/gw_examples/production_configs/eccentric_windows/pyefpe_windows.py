"""Native pyEFPE polarizations with orbital elements specified at a local f22.

Model source: gmorras/pyEFPE, SHA 5399e06cebdc8cc776b9b5ac11cd1470d12d33b6.
The spin transform and phase conventions follow bilby_EFPE.source.EFPE_binary_black_hole.
"""
from functools import partial
from types import FunctionType

import lal
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from bilby.gw.conversion import bilby_to_lalsimulation_spins
from pyEFPE import pyEFPE
from pyEFPE.waveform.functions import derivatives_prec_avg, solve_ivp_RR_eqs_t
from pyEFPE.waveform.EFPE import t_sun_s


class PyEFPEDomainError(ValueError):
    """The source parameters do not define a valid modeled orbit."""


def _solve_from_anchor(v, pn, yf, m1, m2, sz1, sz2, sp1, sp2, *,
                       start_frequency, duration, rtol, atol):
    def rhs(t, state):
        return derivatives_prec_avg(state[0], max(state[1], 0.), state[4],
                                    pn, m1, m2, sz1, sz2, sp1, sp2)

    def at_start(t, state):
        f22 = (state[0] * np.sqrt(max(1.-state[1], 0.)))**3 / (np.pi*(m1+m2))
        return f22 - start_frequency

    at_start.terminal = True
    # The ODE is autonomous. If we have already integrated for a full master frame
    # before the pivot, still earlier times cannot contribute to any requested window.
    backward = solve_ivp(rhs, (0., -duration-1.), v, events=at_start,
                         rtol=rtol, atol=atol, method='RK45')
    initial = backward.y[:, -1]
    if not backward.success or not np.all(np.isfinite(initial)) or not 0 <= initial[1] < 1:
        raise PyEFPEDomainError('Backward pyEFPE orbit failed before the requested start.')
    # Keeping the eight evolved state variables AND the pivot's precession constants
    # preserves mean anomaly, orbital phase, spin/orbit geometry and observer frame.
    return solve_ivp_RR_eqs_t(initial, pn, yf, m1, m2, sz1, sz2, sp1, sp2,
                              rtol=rtol, atol=atol)


def model(parameters, reference_frequency, start_frequency, duration):
    p = parameters
    fref, flow = float(reference_frequency), float(start_frequency)
    if not 0 < flow <= fref or duration <= 0:
        raise ValueError('Expected 0 < generation start <= reference frequency and positive duration.')
    m1, m2, e = p['mass_1'], p['mass_2'], p['eccentricity']
    if not 0 < m2 <= m1 or not 0 <= e < 1 or p['luminosity_distance'] <= 0:
        raise PyEFPEDomainError('Invalid component masses, distance or eccentricity.')
    if (np.pi*t_sun_s*(m1+m2)*fref)**(1/3) >= np.sqrt((1-e*e)/6):
        raise PyEFPEDomainError('Reference orbit is at or above the native pyEFPE ISCO.')
    if 'a_1' in p:
        spins = bilby_to_lalsimulation_spins(
            p['theta_jn'], p['phi_jl'], p['tilt_1'], p['tilt_2'], p['phi_12'],
            p['a_1'], p['a_2'], m1*lal.MSUN_SI, m2*lal.MSUN_SI, fref, p['phase'])
    else:
        spins = (p['theta_jn'], 0., 0., p['chi_1'], 0., 0., p['chi_2'])
    options = dict(mass1=m1, mass2=m2, e_start=e, distance=p['luminosity_distance'],
                   f22_start=fref, phi_start=p['phase'],
                   mean_anomaly_start=p['mean_anomaly'] if 'mean_anomaly' in p else p['mean_per_ano'],
                   inclination=spins[0], **dict(zip(
                       ('spin1x','spin1y','spin1z','spin2x','spin2y','spin2z'), spins[1:])))
    if flow == fref:
        return pyEFPE(options)
    # The pinned upstream constructor calls the ODE routine by module name. Give
    # this invocation its own globals so all other upstream setup, mode selection,
    # interpolation and epoch conventions run unmodified. No shared globals change.
    ctor = pyEFPE.__init__
    fn = partial(_solve_from_anchor, start_frequency=flow, duration=duration)
    scoped = FunctionType(ctor.__code__, {**ctor.__globals__, 'solve_ivp_RR_eqs_t': fn},
                          ctor.__name__, ctor.__defaults__, ctor.__closure__)
    obj = pyEFPE.__new__(pyEFPE)
    scoped(obj, options)
    return obj


def waveform(parameters, reference_frequency, sampling_frequency, start_frequency, duration,
             local_reference_frequency=None):
    """Return (t, hplus, hcross). Native t is seconds relative to geocentric tc."""
    w = model(parameters, reference_frequency, start_frequency, duration)
    lo, hi = w.sol.all_ts[[0,-1]]
    fs = float(sampling_frequency)
    if fs <= 0:
        raise ValueError('Sampling frequency must be positive.')
    if not np.isfinite(lo+hi) or hi <= lo:
        raise PyEFPEDomainError('Empty or non-finite pyEFPE inspiral.')
    t = np.arange(np.ceil(lo*fs), np.floor(hi*fs)+1.)/fs
    if len(t) < 2:
        raise PyEFPEDomainError('Fewer than two supported pyEFPE time samples.')
    hp, hc = w.generate_tdomain_waveform(t)
    if not (np.isfinite(hp).all() and np.isfinite(hc).all()):
        raise PyEFPEDomainError('Native pyEFPE polarizations are non-finite.')
    if local_reference_frequency is None:
        return t,hp,hc
    if local_reference_frequency==reference_frequency:
        return t,hp,hc,parameters['eccentricity']
    def frequency_difference(time):
        y,e2=w.sol(np.array([time]),idxs=[0,1])[:,0]
        return (y*np.sqrt(1.-e2))**3/(np.pi*(w.m1+w.m2))-local_reference_frequency
    value=np.nan
    if frequency_difference(lo)<=0<=frequency_difference(hi):
        cross=brentq(frequency_difference,lo,hi)
        value=np.sqrt(np.maximum(0.,w.sol(np.array([cross]),idxs=[1])[0,0]))
    return t,hp,hc,value

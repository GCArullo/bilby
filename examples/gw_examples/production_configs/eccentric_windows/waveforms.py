"""Native eccentric IMR polarizations for independent time-window likelihoods.

The inputs (e, radial anomaly) label the state at the specified orbit-averaged
quadrupole frequency. Frequencies are detector Hz and masses are detector-frame
solar masses. Time zero is the native model merger epoch. No taper is applied.
"""
import numpy as np
import lal
from scipy.signal import find_peaks, resample_poly


class EOBDomainError(ValueError):
    """The requested orbital state or its required time extension is unsupported."""


SEOB_MODES = ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
DALI_MODES = ((2, 2), (2, 1), (3, 3), (4, 4))


def _seob_native(p, fs, pivot, modes, back):
    from pyseobnr.generate_waveform import GenerateWaveform

    msec = (p['mass_1'] + p['mass_2']) * lal.MTSUN_SI
    kw = dict(approximant='SEOBNRv5EHM', mass1=p['mass_1'], mass2=p['mass_2'],
              spin1z=p['chi_1'], spin2z=p['chi_2'], eccentricity=p['eccentricity'],
              rel_anomaly=p['rel_anomaly'], phi_ref=p['phase'], inclination=p['theta_jn'],
              distance=p['luminosity_distance'], ModeArray=list(modes), deltaT=1/fs,
              EccIC=1, f22_start=pivot, f_ref=pivot, t_backwards=back/msec,
              warning_bwd_int=False, warning_secular_bwd_int=False)
    generator = GenerateWaveform(kw)
    try:
        hp, hc = generator.generate_td_polarizations()
    except (ValueError, RuntimeError, FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        # Exception originates inside the eccentric EOB dynamics/waveform backend.
        raise EOBDomainError(f'SEOBNRv5EHM physical generation failure: {exc}') from exc
    t = float(hp.epoch) + np.arange(len(hp.data.data)) / fs
    if len(t) < 3 or not (t[0] < 0 < t[-1]):
        raise EOBDomainError("SEOBNRv5EHM did not return a merger-spanning waveform")
    dyn = generator._model.dynamics
    times = t[0] + (dyn[:, 0] - dyn[0, 0])*msec
    favg = dyn[:, 7]**1.5/(np.pi*msec)
    return t, hp.data.data.copy(), hc.data.data.copy(), times, favg, dyn[:,5]


def _seob(p, fs, pivot, floor, duration, modes, local):
    t,hp,hc,tdyn,favg,ecc = _seob_native(p,fs,pivot,modes,0.)
    # Some starting states trigger the model's automatic secular rewind to
    # its minimum initial separation. Interpolate the *supplied* reference on
    # the native frequency trajectory to measure its true time relative to peak.
    tref = np.interp(pivot, favg, tdyn)
    if pivot > floor and t[0] > -duration and favg[0] > floor*(1+1e-6):
        requested = max(0., duration + tref) + 2/fs
        # Don't integrate far into an unbound past merely to fill data before
        # the generation floor. Stop once the first relevant sample is covered.
        lo, hi = 0., None
        back = min(requested, _floor_time_guess(p,pivot,floor))
        for _ in range(22):
            try:
                candidate = _seob_native(p,fs,pivot,modes,back)
            except EOBDomainError:
                hi = back
            else:
                t,hp,hc,tdyn,favg,ecc = candidate
                if t[0] <= -duration + 1/fs or favg[0] <= floor*(1+1e-6):
                    break
                if back >= requested-1/fs:
                    raise EOBDomainError('SEOB backward termination precedes requested signal coverage')
                lo = back
            if hi is None:
                back=min(requested,2*max(back,1/fs))
            else:
                if hi-lo < 1/fs:
                    raise EOBDomainError('SEOB cannot extend to the needed window or generation floor')
                back=(hi+lo)/2
        else:
            raise EOBDomainError('SEOB backward coverage could not be established')
    t_floor=np.interp(floor,favg,tdyn)
    start=np.searchsorted(t,t_floor-0.51/fs) if favg[0] < floor else 0
    value = None if local is None else _first_crossing(favg,ecc,local)
    return t[start:],hp[start:],hc[start:],value


def _floor_time_guess(p,pivot,floor):
    """Guess duration only; the native evolution defines actual coverage."""
    mc=(p['mass_1']*p['mass_2'])**0.6/(p['mass_1']+p['mass_2'])**0.2
    e=p['eccentricity']
    scale=5/256*(np.pi**(-8/3))*(mc*lal.MTSUN_SI)**(-5/3)
    flux=(1+73*e*e/24+37*e**4/96)/(1-e*e)**3.5
    return max(1/pivot, 1.15*scale*(floor**(-8/3)-pivot**(-8/3))/flux)


def _dali_native(p,fs,pivot,modes,back):
    import EOBRun_module

    kwargs=dict(M=p['mass_1']+p['mass_2'],q=p['mass_1']/p['mass_2'],
                chi1=p['chi_1'],chi2=p['chi_2'],LambdaAl2=0.,LambdaBl2=0.,
                distance=p['luminosity_distance'],inclination=p['theta_jn'],
                coalescence_angle=p['phase'],ecc=p['eccentricity'],anomaly=p['rel_anomaly'],
                ecc_freq=3,ecc_ics=2,initial_frequency=pivot,domain=0,arg_out='yes',
                use_geometric_units='no',interp_uniform_grid='yes',srate_interp=fs,
                use_mode_lm=[l*(l-1)//2+m-2 for l,m in modes],lal_tetrad_conventions='yes',
                time_shift_TD='yes' if not back else 'no',output_hpc='no',
                output_multipoles='no',output_dynamics='no',model='Dali')
    if back:
        kwargs.update(backwards='yes',ode_tmax=back,ode_stop_after_peak='no')
    try:
        t,hp,hc,_,dyn=EOBRun_module.EOBRunPy(kwargs)
    except RuntimeError as exc:
        raise EOBDomainError(f'Dalí physical generation failure: {exc}') from exc
    if len(t)<3 or not np.all(np.isfinite(hp)) or not np.all(np.isfinite(hc)):
        raise EOBDomainError('Dalí returned a short or non-finite waveform')
    return t,hp,hc,dyn


def _dali_floor(back_dyn, msec, pivot, floor):
    # natively evolving the same reference orbit backwards yields phi(t) and
    # r(t), but Dalí exports only instantaneous Omega. Measure the secular
    # quadrupole frequency between consecutive periastra, including precession.
    # Add apastra as interleaved estimates of the same radial-period average.
    t=back_dyn['t']*msec
    phi=back_dyn['phi']
    rad=back_dyn['r']
    times, frequencies = [0.], [pivot]
    for extrema in (find_peaks(rad)[0],find_peaks(-rad)[0]):
        if len(extrema)>1:
            times.extend((t[extrema[1:]]+t[extrema[:-1]])/2)
            frequencies.extend(-np.diff(phi[extrema])/(np.pi*np.diff(t[extrema])))
    if len(times)==1:
        # A monotone quasi-circular radius has no resolvable turning points.
        # The average over one revolution replaces the radial-period average.
        angle=-phi
        if angle[-1] > 2*np.pi and np.all(np.diff(angle)>0):
            edges=np.interp(np.arange(0,angle[-1],np.pi),angle,t)
            times.extend((edges[2:]+edges[:-2])/2)
            frequencies.extend(2./(edges[2:]-edges[:-2]))
    order=np.argsort(times)
    ts,fs=np.asarray(times)[order],np.asarray(frequencies)[order]
    crossed=np.flatnonzero(fs<=floor)
    if len(crossed):
        j=crossed[0]
        return float(np.interp(floor,fs[j-1:j+1][::-1],ts[j-1:j+1][::-1]))
    return None


def _first_crossing(f, value, pivot):
    # Never extrapolate an orbit through plunge or beyond the modeled trajectory.
    hits=np.flatnonzero((f[:-1]<=pivot) & (f[1:]>=pivot) & (f[1:]>f[:-1]))
    if not len(hits):
        return np.nan
    i=hits[0]
    return float(np.interp(pivot,f[i:i+2],value[i:i+2]))


def _dali_local_eccentricity(dyn, msec, local, circular):
    # Dalí has no evolved eccentricity state. Estimate e_r from pericentre
    # and apocentre radius envelopes evaluated at a common orbit-averaged f22.
    t,phi,r=(np.asarray(dyn[k]) for k in ('t','phi','r'))
    if circular:
        return _first_crossing(np.asarray(dyn['MOmega'])/(np.pi*msec),np.zeros_like(t),local)
    peri=find_peaks(-r)[0]
    apo=find_peaks(r)[0]
    if min(len(peri),len(apo))<2:
        return np.nan
    tm=np.concatenate([.5*(t[turns[1:]]+t[turns[:-1]]) for turns in (peri,apo)])
    fm=np.concatenate([np.diff(phi[turns])/(np.pi*msec*np.diff(t[turns])) for turns in (peri,apo)])
    order=np.argsort(tm)
    time=_first_crossing(fm[order],tm[order],local)
    if not max(t[peri[0]],t[apo[0]])<=time<=min(t[peri[-1]],t[apo[-1]]):
        return np.nan
    rp=np.interp(time,t[peri],r[peri])
    ra=np.interp(time,t[apo],r[apo])
    return (ra-rp)/(ra+rp) if ra>=rp else np.nan


def _dali(p,fs,pivot,floor,duration,modes,local):
    t,hp,hc,dyn = _dali_native(p,fs,pivot,modes,0.)
    msec=(p['mass_1']+p['mass_2'])*lal.MTSUN_SI
    value=None if local is None else _dali_local_eccentricity(dyn,msec,local,p['eccentricity']==0.)
    if not t[0]<0<t[-1]:
        raise EOBDomainError('Dalí did not reach a merger epoch')
    needed=duration+t[0]
    if pivot<=floor or needed<=1/fs:
        return t,hp,hc,value
    lo,hi=0.,None
    back=min(needed+2/fs,_floor_time_guess(p,pivot,floor)+3/floor)
    for _ in range(22):
        try:
            tb,hpb,hcb,dyn=_dali_native(p,fs,pivot,modes,back)
            if dyn['phi'][-1]>=dyn['phi'][0]:
                raise RuntimeError("Installed Dalí backend does not implement native backward orbital evolution")
            stop=_dali_floor(dyn,msec,pivot,floor)
        except EOBDomainError:
            hi=back
        else:
            if stop is not None or tb[-1]>=needed-1/fs:
                n=len(tb) if stop is None else np.searchsorted(tb,stop,side='right')
                # Use the common reference sample exactly once.
                return (np.r_[t[0]-tb[1:n][::-1],t],
                        np.r_[hpb[1:n][::-1],hp],np.r_[hcb[1:n][::-1],hc],value)
            if back>=needed+1/fs:
                raise EOBDomainError('Dalí backward termination precedes requested signal coverage')
            lo=back
        if hi is None:
            back=min(needed+2/fs,2*max(back,1/fs))
        else:
            if hi-lo<1/fs:
                raise EOBDomainError('Dalí cannot extend to the needed window or generation floor')
            back=(lo+hi)/2
    raise EOBDomainError('Dalí backward coverage could not be established')


def waveform(model, parameters, reference_frequency, sampling_frequency, start_frequency, duration,
             local_reference_frequency=None):
    """Return (t relative to geocentric merger, plus, cross), without taper.

    duration counts needed seconds *before* the peak, including the caller's
    padding. An optional local_reference_frequency also returns the local eccentricity
    or NaN if unresolved. start_frequency is the generation floor. Orbital phase
    and radial anomaly are model-native angular coordinates at reference_frequency.
    Dalí uses true anomaly; SEOB uses relativistic anomaly. The common uniform
    angular prior matches the direct model-comparison convention of arXiv:2605.28716.
    """
    modes_by_model={'SEOBNRv5EHM':SEOB_MODES,'TEOBResumS-Dali':DALI_MODES}
    defaults=modes_by_model[model]
    p=dict(parameters)
    for j in (1,2):
        if f'chi_{j}' not in p:
            p[f'chi_{j}']=p[f'spin_{j}z']
    if 'rel_anomaly' not in p:
        p['rel_anomaly']=p['mean_per_ano']
    if not (p['mass_1']>=p['mass_2']>0 and abs(p['chi_1'])<=1 and abs(p['chi_2'])<=1
            and 0<=p['eccentricity']<1 and p['luminosity_distance']>0):
        raise EOBDomainError('Unphysical aligned-spin eccentric binary')
    if not 0 < start_frequency <= reference_frequency or sampling_frequency<=0 or duration<0:
        raise ValueError('Invalid reference, frequency floor, sample rate, or requested duration')
    modes=[tuple(map(int,m)) for m in p.get('mode_array',defaults)]
    if not set(modes)<=set(defaults) or (2,2) not in modes:
        raise ValueError(f'Unsupported {model} mode set {modes}')
    msec=(p['mass_1']+p['mass_2'])*lal.MTSUN_SI
    fs=float(sampling_frequency)
    mult=max(1,int(2**np.ceil(np.log2(.56*max(m for _,m in modes)/(np.pi*msec*fs)))))
    fun=_seob if model=='SEOBNRv5EHM' else _dali
    local=local_reference_frequency
    t,hp,hc,value=fun(p,fs*mult,reference_frequency,start_frequency,duration,modes,
                      None if local==reference_frequency else local)
    if not len(t) or not (np.isfinite(hp).all() and np.isfinite(hc).all()):
        raise EOBDomainError('No finite strain in the requested model domain')
    if mult>1:
        # Filter continuously across the local reference before decimation.
        hp=resample_poly(hp,1,mult);hc=resample_poly(hc,1,mult)
    out=(t[0]+np.arange(len(hp))/fs,hp,hc)
    if local is None:
        return out
    return (*out,p['eccentricity'] if local==reference_frequency else value)

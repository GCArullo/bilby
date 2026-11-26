"""Run one independent, noise-referenced Bilby analysis of one retained time window."""
import argparse
import hashlib
import json
from pathlib import Path

import bilby
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq
from scipy.special import logsumexp

from bilby.gw.detector import get_empty_interferometer
from bilby.gw.detector.calibration import CubicSpline
from bilby.gw.likelihood.time_domain import _GohbergSemenculToeplitzInverse as GS
from bilby.gw.utils import zenith_azimuth_to_ra_dec
from prepare_windows import HERE, STRAIN_UNIT


def load_priors(source, filename):
    if filename.endswith('.prior'):
        return bilby.gw.prior.BBHPriorDict(filename=str(source/filename))
    return bilby.core.prior.PriorDict.from_json(source/filename)


class WindowLikelihood(bilby.Likelihood):
    def __init__(self, base, event, model, tag, config, priors):
        super().__init__()
        self.event = json.loads((HERE/'windows.json').read_text())[event]
        self.window = self.event['windows'][tag]
        self.model = model
        self.config = config
        self.fs = int(config['fs'])
        self.n = int(round(self.event['duration']*self.fs))
        self.peak_index = self.n - round(self.event['post_trigger_duration']*self.fs)
        self.freq = rfftfreq(self.n,1/self.fs)
        self.detectors = {}
        self.frame = [get_empty_interferometer(x) for x in config['sky_frame']]
        for det in config['detectors']:
            ifo = get_empty_interferometer(det)
            pth = base/'prepared'/event/config['name']/f'{tag}_{det}.npz'
            with np.load(pth) as z:
                start_index = int(round((float(z['center'])-float(z['t0']))*self.fs)) - self.peak_index
                i, j = int(z['i'])-start_index, int(z['j'])-start_index
                if not 0 <= i < j <= self.n: raise ValueError(f'Window outside template grid: {det}')
                active=(self.freq>=z['band'][0]) & (self.freq<=z['band'][1])
                cal=None
                if config.get('calibration_nodes',0):
                    knots=[priors[f'recalib_{det}_frequency_{k}'].peak for k in range(config['calibration_nodes'])]
                    cal=CubicSpline(f'recalib_{det}_',knots[0],knots[-1],len(knots))
                self.detectors[det]=(ifo,float(z['t0']),start_index,slice(i,j),
                    GS.from_acf_and_generator(z['acf'],z['x']),z['precision_strain'],active,cal)
        self.ref_distance = 1000.
        self.distance_prior = None
        if config['distance_marginalization']:
            self.distance_prior=priors['luminosity_distance']
            # Log-spaced quadrature resolves relative amplitude even at the small-distance end.
            logd=np.linspace(np.log(self.distance_prior.minimum),np.log(self.distance_prior.maximum),4097)
            self.distances=np.exp(logd)
            self.distance_scale=self.ref_distance/self.distances
            weights=self.distance_prior.prob(self.distances)*self.distances
            weights[[0,-1]]*=.5
            with np.errstate(divide='ignore'):
                self.log_weights=np.log(weights/weights.sum())
        self.meta_data=dict(model=model,window=self.window,config=config,
                            normalization='log likelihood relative to fixed window noise')
    def params(self,p):
        p=dict(p)
        if 'mass_1' not in p or 'mass_2' not in p:
            p['mass_1'],p['mass_2']=bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(p['chirp_mass'],p['mass_ratio'])
        tkey=self.config['time_reference']
        if tkey=='geocenter': tkey='geocent'
        time=p[tkey+'_time']
        if 'zenith' in p and 'azimuth' in p:
            p['ra'],p['dec']=zenith_azimuth_to_ra_dec(p['zenith'],p['azimuth'],time,self.frame)
        if tkey!='geocent':
            p['geocent_time']=time-self.detectors[tkey][0].time_delay_from_geocenter(p['ra'],p['dec'],time)
        return p
    def inner_products(self,parameters):
        p=self.params(parameters)
        if self.distance_prior is not None: p['luminosity_distance']=self.ref_distance
        flow=self.config['waveform_start']
        pivot=self.window['f_ref']
        if self.model=='pyEFPE':
            from pyefpe_windows import waveform, PyEFPEDomainError as DomainError
            args=(p,pivot,self.fs,flow,self.event['duration'])
        else:
            from waveforms import waveform, EOBDomainError as DomainError
            args=(self.model,p,pivot,self.fs,flow,max(0.,-self.window['bounds'][0])+.35)
        try:
            t,hp,hc=waveform(*args)
        except DomainError as error:
            raise WaveformDomainError(str(error)) from error
        if len(t)<2 or len(t)!=len(hp) or len(t)!=len(hc): raise ValueError('Invalid waveform size')
        if not np.isclose((t[-1]-t[0])/(len(t)-1),1/self.fs,rtol=1e-7):
            raise ValueError('Waveform sample rate differs from likelihood rate')
        first=round(t[0]*self.fs)+self.peak_index
        remainder=t[0]*self.fs-round(t[0]*self.fs)
        i0=max(0,-first); i1=min(len(t),self.n-first)
        if i1<=i0: return 0.,0.
        pol=np.zeros((2,self.n))
        pol[:,first+i0:first+i1]=np.asarray([hp[i0:i1],hc[i0:i1]])/STRAIN_UNIT
        # Suppress the numerical turn-on before the retained signal-bearing region.
        taper_n=min(i1-i0,round(self.fs*2/flow))
        pol[:,first+i0:first+i0+taper_n]*=np.sin(np.linspace(0.,np.pi/2,taper_n))**2
        hpf,hcf=rfft(pol,axis=1)
        dh=hh=0.
        ra,dec,tc,psi=p['ra'],p['dec'],p['geocent_time'],p['psi']
        for det,(ifo,t0,idx,sl,inv,wd,active,cal) in self.detectors.items():
            delay=ifo.time_delay_from_geocenter(ra,dec,tc)
            dt=(tc-t0)+delay-(idx+self.peak_index-remainder)/self.fs
            fp=ifo.antenna_response(ra,dec,tc,psi,'plus');fc=ifo.antenna_response(ra,dec,tc,psi,'cross')
            # The window covariance implements the science band. A brick-wall
            # template filter here would mix signal across the window boundaries.
            hfreq=(fp*hpf+fc*hcf)*np.exp((-2j*np.pi*dt)*self.freq)
            if cal is not None:
                # The calibration spline is published only inside its band.
                # Extend its endpoint values continuously into the suppressed band.
                f=self.freq[active]
                curve=cal.get_calibration_factor(f,**p)
                hfreq[active]*=curve
                hfreq[self.freq<f[0]]*=curve[0]
                hfreq[self.freq>f[-1]]*=curve[-1]
            h=np.diff(irfft(hfreq,n=self.n)[sl])
            dh+=h@wd
            hh+=h@inv.matvec(h)
        if not np.isfinite([dh,hh]).all() or hh<0: raise FloatingPointError('Invalid waveform quadratic')
        return dh,hh
    def noise_log_likelihood(self):
        return 0.
    def log_likelihood(self,parameters):
        try:
            dh,hh=self.inner_products(parameters)
        except WaveformDomainError:
            return -np.inf
        if self.distance_prior is None: return float(dh-.5*hh)
        return float(logsumexp(self.log_weights+self.distance_scale*dh-.5*self.distance_scale**2*hh))


class WaveformDomainError(ValueError):
    """A sampled point outside the documented waveform domain."""


def add_derived_samples(frame, likelihood, priors):
    # Recover distances from the same conditional quadrature used in sampling.
    out=frame.copy()
    rows=out.to_dict('records')
    derived=[likelihood.params(p) for p in rows]
    for key in ('geocent_time','ra','dec','mass_1','mass_2'):
        out[key]=[p[key] for p in derived]
    if likelihood.distance_prior is not None:
        draws=[]
        for p in derived:
            dh,hh=likelihood.inner_products(p)
            weights=(likelihood.log_weights+likelihood.distance_scale*dh
                     -.5*likelihood.distance_scale**2*hh)
            draws.append(bilby.core.utils.random.rng.choice(
                likelihood.distances, p=np.exp(weights-logsumexp(weights))))
        out['luminosity_distance']=draws
    out['eccentricity_reference_hz']=likelihood.window['f_ref']
    return out


def main():
    a=argparse.ArgumentParser()
    a.add_argument('base',type=Path); a.add_argument('event');a.add_argument('model')
    a.add_argument('window');a.add_argument('level',choices=['full','half']);a.add_argument('chain',type=int)
    a.add_argument('--check',action='store_true')
    v=a.parse_args()
    name='pyefpe' if v.model=='pyEFPE' else 'aligned'
    source=v.base/'inputs'/v.event
    config=json.loads((source/f'{name}_run.json').read_text())
    priors=load_priors(source,config['priors'])
    like=WindowLikelihood(v.base,v.event,v.model,v.window,config,priors)
    kw=dict(config['sampler']); full=int(kw['nlive'])
    kw['nlive']=full if v.level=='full' else full//2
    label=f'{v.event}_{v.model}_{v.window}_{v.level}_c{v.chain}'
    out=v.base/'runs'/label
    seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:4],'big')
    bilby.core.utils.random.seed(seed)
    if like.distance_prior is not None:
        priors['luminosity_distance']=like.ref_distance
    if v.check:
        p=priors.sample()
        p.update(config['test_parameters'])
        p['eccentricity']=like.window['ecc_ml']
        if 'e_ref' in p: p['e_ref']=like.window['ecc_ml']
        dh,hh=like.inner_products(p)
        value=like.log_likelihood(p)
        if not np.isfinite(value) or hh<=0: raise ArithmeticError(f'Preflight failed: {dh},{hh},{value}')
        report=dict(event=v.event,model=v.model,window=v.window,dh=dh,hh=hh,log_ratio=value,
                    nlive=kw['nlive'],maxmcmc=kw['maxmcmc'])
        # Exercise a nearby eccentric signal and the whole prior-to-likelihood interface.
        varied=dict(p)
        varied['eccentricity']=.8*p['eccentricity']
        if 'e_ref' in varied: varied['e_ref']=varied['eccentricity']
        second=like.log_likelihood(varied)
        if not np.isfinite(second) or abs(second-value)<1e-10:
            raise ValueError(f'Local eccentricity has no measurable effect in preflight: {second}, {value}')
        from hashlib import sha256
        from submit_windows import scientific_digest
        report['sha256_code']=scientific_digest(HERE,v.model)
        report.update(passed=True,perturbed_log_ratio=second,
            sha256_config=sha256((source/f'{name}_run.json').read_bytes()).hexdigest(),
            sha256_validation=sha256((v.base/'prepared'/v.event/name/'validation.json').read_bytes()).hexdigest())
        dest=v.base/'preflight'/v.event/v.model
        dest.mkdir(parents=True,exist_ok=True)
        tmp=dest/f'{v.window}.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(dest/f'{v.window}.json')
        print(json.dumps(report),flush=True)
        return
    bilby.run_sampler(likelihood=like,priors=priors,sampler='dynesty',outdir=str(out),
                      label=label,use_ratio=True,seed=seed,conversion_function=add_derived_samples,**kw)


if __name__=='__main__':
    main()

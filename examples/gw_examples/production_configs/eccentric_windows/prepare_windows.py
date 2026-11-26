"""Prepare fixed detector slices and validate the patched, marginal TD covariances."""
import argparse
import json
import os
from pathlib import Path

import lal
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.linalg import matmul_toeplitz
from scipy.sparse.linalg import LinearOperator, cg

from bilby.gw.detector import get_empty_interferometer
from bilby.gw.likelihood.time_domain import _GohbergSemenculToeplitzInverse as GS

HERE = Path(__file__).resolve().parent
STRAIN_UNIT = 1e-21


def fft_inverse_generator(acf, spectrum):
    """Circulant-preconditioned solve of the principal Toeplitz system C x = e0."""
    n = len(acf)
    size = 2 * (len(spectrum) - 1)
    pad = next_fast_len(2*n-1, real=True)
    kernel = rfft(np.r_[acf, np.zeros(pad-2*n+1), acf[:0:-1]])
    product = lambda v: irfft(kernel*rfft(v, pad), pad)[:n]
    prec = lambda v: irfft(rfft(v, size)/spectrum, size)[:n]
    operator = LinearOperator((n,n), matvec=product, dtype=float)
    preconditioner = LinearOperator((n,n), matvec=prec, dtype=float)
    rhs = np.zeros(n)
    rhs[0] = 1.
    x, info = cg(operator, rhs, M=preconditioner, rtol=1e-11, atol=0., maxiter=350)
    if info or not np.isfinite(x).all() or np.linalg.norm(product(x)-rhs)>1e-8:
        x = GS.from_acf(acf).x
    return x


def read_strain(path, fs):
    with np.load(path) as raw:
        t0 = float(raw['t0'])
        oldfs = float(raw['fs'])
        data = np.asarray(raw['strain'], dtype=float)
    if oldfs != fs:
        if oldfs < fs:
            raise ValueError(f'{path}: native rate {oldfs} below analysis rate {fs}')
        h = lal.CreateREAL8TimeSeries('strain', lal.LIGOTimeGPS(t0), 0, 1/oldfs, lal.StrainUnit, len(data))
        h.data.data[:] = data
        lal.ResampleREAL8TimeSeries(h, 1/fs)
        data = h.data.data.copy()
        t0 = float(h.epoch)
    if not np.isfinite(data).all():
        raise ValueError(f'{path}: nonfinite strain')
    return t0, data


def prepare(base, event, setup):
    plan = json.loads((HERE / 'windows.json').read_text())[event]
    source = base / 'inputs' / event
    fs = int(setup['fs'])
    n_parent = int(round(plan['duration'] * fs))
    f = rfftfreq(n_parent, 1/fs)
    folder = base / 'prepared' / event / setup['name']
    folder.mkdir(parents=True,exist_ok=True)
    validation=folder/'validation.json'
    validation.unlink(missing_ok=True)
    report = {}
    with np.load(source/setup.get('psd_file','psds.npz')) as psds:
        for det in setup['detectors']:
            ifo=get_empty_interferometer(det)
            center=plan['geocent_time'] + ifo.time_delay_from_geocenter(plan['ra'],plan['dec'],plan['geocent_time'])
            t0, data=read_strain(source/f'strain_{det}.npz', fs)
            flow,fhigh=setup['band'][det]
            tab=psds[det]
            if not np.all(np.diff(tab[:,0])>0):
                raise ValueError(f'{det}: unordered PSD frequencies')
            s=np.interp(f,tab[:,0],tab[:,1],left=np.nan,right=np.nan)
            band=(f>=flow)&(f<=fhigh)
            valid=band & np.isfinite(s) & (s>0) & (s<1e-25)
            if not valid.any():
                raise ValueError(f'{det}: no physical PSD bins')
            # In-window first differences cancel a constant strain offset. Their
            # transfer function is applied explicitly to both waveform and PSD.
            # The finite stopband level is chosen in these better-scaled coordinates.
            s *= (2*np.sin(np.pi*f/fs))**2
            ceiling=1e7*np.min(s[valid])
            patch=~valid | (s>ceiling)
            s[patch]=ceiling
            # The parent covariance is circulant. Its smallest/largest spectral
            # eigenvalues bound every window's principal covariance submatrix.
            spectrum=fs/2*s/STRAIN_UNIT**2
            bound=spectrum.max()/spectrum.min()
            if not (1<=bound<=1.000001e7):
                raise ValueError(f'{det}: invalid condition bound {bound}')
            parent_acf=irfft(spectrum,n=n_parent)
            anchor=(center-t0)*fs
            for window,w in plan['windows'].items():
                i,j=np.ceil(anchor+fs*np.array(w['bounds'])).astype(int)
                if not (0<=i<j<=len(data) and j-i<=n_parent):
                    raise ValueError(f'{det}: incomplete real strain for {window}')
                n=j-i-1
                ac=parent_acf[:n]
                x=fft_inverse_generator(ac,spectrum)
                inverse=GS.from_acf_and_generator(ac,x)
                check=np.random.default_rng(5493).normal(size=n)
                v=inverse.matvec(check)
                err=np.linalg.norm(matmul_toeplitz(ac,v)-check)/np.linalg.norm(check)
                if x[0]<=0 or np.dot(check,v)<=0 or not np.isfinite(err) or err>2e-5:
                    raise ValueError(f'{det}/{window}: invalid inverse, residual {err}')
                y=np.diff(data[i:j])/STRAIN_UNIT
                wi=inverse.matvec(y)
                dnorm=float(y@wi)
                if not np.isfinite(dnorm) or dnorm<=0:
                    raise ValueError(f'{det}/{window}: invalid data quadratic')
                out=folder/f'{window}_{det}.npz'
                tmp=out.with_suffix('.partial.npz')
                np.savez(tmp, strain=y, acf=ac, x=x, precision_strain=wi,
                         t0=t0, i=i,j=j,fs=fs,band=[flow,fhigh],center=center)
                os.replace(tmp,out)
                report[f'{window}_{det}']=dict(start_index=int(i),stop_index=int(j),source_epoch=t0,
                       duration_s=(j-i)/fs,first_differences=int(n),condition_upper_bound=float(bound),inverse_relative_residual=float(err),
                       patched_in_band=int(np.sum(patch&band)),outside_band=int(np.sum(~band)),
                       psd_ceiling=float(ceiling), raw_noise_quadratic_per_sample=dnorm/n)
            for tags in plan['designs'].values():
                for a,b in zip(tags,tags[1:]):
                    if report[f'{a}_{det}']['stop_index']!=report[f'{b}_{det}']['start_index']:
                        raise ValueError(f'{det}: sample gap or overlap')
    tmp=validation.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,validation)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path); parser.add_argument('event'); parser.add_argument('setup')
    a=parser.parse_args()
    cfg=json.loads((a.base/'inputs'/a.event/f'{a.setup}_run.json').read_text())
    prepare(a.base,a.event,cfg)

"""Build published inputs for GW190521 and GW231123 from the event releases.

Use project/support/td-ecc-bbh for the v6EHM Bilby HDF5s. RAW holds the original
GW190521 discovery posterior HDF5 and the GWOSC 32s 16-kHz HDF5 in H1,L1,V1.
For GW231123 extract posterior_samples.h5 and the H1 glitch-subtracted GWF from
Zenodo 17437902 into RAW. Livingston is read from GWOSC at the native 16 kHz.
"""
import argparse
import ast
import json
import logging
from pathlib import Path
import re

import h5py
import numpy as np

from waveforms import waveform, EOBDomainError


L1_URL=('https://gwosc.org/archive/data/O4a_16KHZ_R1/1384120320/'
        'L-L1_GWOSC_O4a_16KHZ_R1-1384779776-4096.hdf5')


def hdf_strain(h, start=None, stop=None):
    data=h['strain/Strain']
    epoch=float(data.attrs['Xstart'])
    fs=round(1/float(data.attrs['Xspacing']))
    if start is None:
        start=epoch
        stop=epoch+len(data)/fs
    i,j=round((start-epoch)*fs),round((stop-epoch)*fs)
    if not 0 <= i < j <= len(data):
        raise ValueError('Source does not cover target times')
    return start,fs,data[i:j]


def stage(project, raw, base, event):
    dest=base/'inputs'/event
    dest.mkdir(parents=True,exist_ok=True)
    file=next((project/'support/td-ecc-bbh').glob(event+'*_v6EHM_result.hdf5'))
    with h5py.File(file) as h:
        args=h['meta_data/command_line_args']
        band_lo,band_hi=[ast.literal_eval(args[key][()].decode()) for key in ('minimum_frequency','maximum_frequency')]
        dets=list(band_hi)
        ref=float(args['reference_frequency'][()])
        floor={'GW190521':4.,'GW231123':5.5}[event]
        fs=int(args['sampling_frequency'][()])
        sam=ast.literal_eval(args['sampler_kwargs'][()].decode())
        # Published Bilby version uses these Dynesty defaults when omitted.
        sam.setdefault('maxmcmc',5000);sam.setdefault('nact',2)
        (dest/'aligned_priors.json').write_bytes(h['priors'][()]+b'\n')
        post=h['posterior']
        def row(i):
            return {k:float(v[i]) for k,v in post.items() if v.dtype.kind in 'fi' and np.isfinite(v[i])}
        ll=post['log_likelihood'][:]
        ml=int(np.argmax(np.where(np.isfinite(ll),ll,-np.inf)))
        test=row(ml)
        # Use the highest ranked release sample that v5 can generate at its
        # early anchor, including the runner's eccentricity perturbation.
        finite=np.flatnonzero(np.isfinite(ll))
        fid={}
        logging.getLogger('pyseobnr').setLevel(logging.CRITICAL)
        for i in finite[np.argsort(ll[finite])[::-1]]:
            p=row(int(i))
            try:
                for scale in (1.,.8):
                    waveform('SEOBNRv5EHM',dict(p,eccentricity=p['eccentricity']*scale),
                             ref,fs,ref,float(args['duration'][()])+.35)
            except EOBDomainError:
                continue
            fid=p
            break
        if not fid:
            raise ValueError('No valid v5 preflight row among the selected published samples')
        config=dict(name='aligned',publication_result=file.name,record=22670485,priors='aligned_priors.json',
                    fs=fs,detectors=dets,band={d:[band_lo[d],band_hi[d]] for d in dets},
                    sky_frame=re.findall(r'[A-Z][0-9]',args['reference_frame'][()].decode()),
                    time_reference=args['time_reference'][()].decode(),calibration_nodes=int(args['spline_calibration_nodes'][()]),
                    distance_marginalization=bool(args['distance_marginalization'][()]),waveform_start=ref,
                    eccentricity_reference_frequency=ref,
                    generation_floor_by_model={'TEOBResumS-Dali':floor,'SEOBNRv5EHM':ref},
                    sampler=sam,n_parallel=int(args['n_parallel'][()]),test_parameters=test,
                    preflight_parameters_by_model={'SEOBNRv5EHM':fid},
                    reference_ml_row=ml,preflight_row_by_model={'SEOBNRv5EHM':int(i)})
    (dest/'aligned_run.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
    discovery=(raw/'GW190521_posterior_samples.h5' if event=='GW190521' else raw/'posterior_samples.h5')
    group='NRSur7dq4' if event=='GW190521' else 'C00:NRSur7dq4'
    with h5py.File(discovery) as h:
        psds={d:h[f'{group}/psds/{d}'][:] for d in dets}
    np.savez_compressed(dest/'psds.npz',**psds)
    manifest={}
    for det in dets:
        if event=='GW190521':
            f=next(raw.glob(f'{det[0]}-{det}_GWOSC_16KHZ_R1-1242442952-32.hdf5'))
            with h5py.File(f) as h:
                start,rate,strain=hdf_strain(h)
            url='https://gwosc.org/eventapi/json/O3_Discovery_Papers/GW190521/v1/'+f.name
            channel=det+':GWOSC-16KHZ_R1_STRAIN'
        elif det=='H1':
            from gwpy.timeseries import TimeSeries
            f=raw/'H1_HOFT_C00_BAYESWAVE_S00-1384782888.gwf'
            channel='H1:GDS-CALIB_STRAIN_CLEAN_BAYESWAVE_S00'
            x=TimeSeries.read(str(f),channel=channel,format='gwf.lalframe')
            start,rate,strain=float(x.t0.value),float(x.sample_rate.value),x.value
            url='https://zenodo.org/records/17437902/files/H1_subtracted_frame.tar.gz'
        else:
            channel='L1:GWOSC-16KHZ_R1_STRAIN'
            url=L1_URL
            cached=raw/'GW231123_L1_raw.npz'
            if cached.exists():
                with np.load(cached) as data:
                    start,rate,strain=float(data['t0']),float(data['fs']),data['strain']
                    if str(data['url'])!=url:raise ValueError('Unexpected origin for Livingston input')
            else:
                import fsspec
                with fsspec.open(url,'rb',block_size=2**20) as stream,h5py.File(stream) as h:
                    start,rate,strain=hdf_strain(h,1384782868,1384782908)
        assert rate>=fs and start<test['geocent_time']-6.1 and start+len(strain)/rate>test['geocent_time']+2.1
        assert np.isfinite(strain).all()
        np.savez(dest/f'strain_{det}.npz',strain=strain,t0=start,fs=rate)
        manifest[det]=dict(url=url,channel=channel,start_gps=start,stop_gps=start+len(strain)/rate,
                           sample_rate_hz=rate,psd_file=discovery.name,psd_dataset=group+'/psds/'+det)
    (dest/'input_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(event,'v6 ML row',ml,'v5 preflight row',config['preflight_row_by_model']['SEOBNRv5EHM'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('project',type=Path);a.add_argument('raw',type=Path);a.add_argument('base',type=Path)
    a.add_argument('events',nargs='+',choices=['GW190521','GW231123'])
    args=a.parse_args()
    for event in args.events: stage(args.project,args.raw,args.base,event)

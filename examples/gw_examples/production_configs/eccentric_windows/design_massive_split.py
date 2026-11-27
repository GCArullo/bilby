"""Choose adjacent equal-SNR windows using fixed event parameters and measured detector PSDs.

python design_massive_split.py INPUT_BASE EVENT PUBLICATION_RESULT [--write-plan]
INPUT_BASE/inputs/EVENT contains aligned_run.json, psds.npz and strain_DET.npz.
"""
import argparse
import json
from pathlib import Path
from functools import lru_cache

import h5py
import numpy as np
from scipy.fft import irfft, rfft, rfftfreq

from bilby.gw.detector import get_empty_interferometer
from bilby.gw.detector.calibration import CubicSpline
from prepare_windows import fft_inverse_generator, GS, HERE, STRAIN_UNIT
from waveforms import waveform


def split_event(base, event, result_file, write_plan=False, v5_row=None, fixed_cut_s=None):
    source = base/'inputs'/event
    config = json.loads((source/'aligned_run.json').read_text())
    fiducial=config['test_parameters']
    p=fiducial
    model='TEOBResumS-Dali' if v5_row is None else 'SEOBNRv5EHM'
    with h5py.File(result_file) as h:
        c = h['meta_data/command_line_args']
        duration,post,ref = (float(c[k][()]) for k in ('duration','post_trigger_duration','reference_frequency'))
        if v5_row is not None:
            p={k:float(v[v5_row]) for k,v in h['posterior'].items()
               if v.dtype.kind in 'fi' and np.isfinite(v[v5_row])}
        published_snr = np.sqrt(sum(p[f'{d}_optimal_snr']**2 for d in config['detectors']))
    fs = int(config['fs'])
    n,peak = round(duration*fs),round((duration-post)*fs)
    time = (np.arange(n)-peak)/fs
    freq = rfftfreq(n,1/fs)
    floor = config['generation_floor_by_model'][model]
    # The common EOB reference and entire padded history are shared by both windows.
    t,hp,hc = waveform(model,p,ref,fs,floor,duration+.35)
    # Anchor a separate face-on 22 signal to the same forward-integration
    # clock. Dalí's reported coalescence epoch can depend on mode content.
    tf,_,_=waveform(model,p,ref,fs,ref,0.)
    tq,qplus,qcross=waveform(model,dict(p,theta_jn=0.,mode_array=[(2,2)]),ref,fs,ref,0.)
    h22_peak=tf[0]+(t[-1]-tf[-1])+(tq[np.argmax(np.hypot(qplus,qcross))]-tq[0])
    ramp = np.sin(.5*np.pi*np.clip((t-t[0])*floor/2,0,1))**2
    # Maintain native sampling and a continuous fractional delay before evaluating slices.
    native_index = (t[0]-time[0])*fs
    start = round(native_index)
    sl = slice(max(0,-start),min(len(t),n-start))
    polarizations = np.zeros((2,n))
    polarizations[:,start+sl.start:start+sl.stop] = np.array([hp[sl]*ramp[sl],hc[sl]*ramp[sl]])/STRAIN_UNIT
    spectra = rfft(polarizations)
    full = np.zeros(n)
    detectors = []
    for det in config['detectors']:
        ifo = get_empty_interferometer(det)
        tc,ra,dec,psi = (p[k] for k in ('geocent_time','ra','dec','psi'))
        anchor_tc,anchor_ra,anchor_dec=(fiducial[k] for k in ('geocent_time','ra','dec'))
        center = anchor_tc+ifo.time_delay_from_geocenter(anchor_ra,anchor_dec,anchor_tc)
        arrival = tc+ifo.time_delay_from_geocenter(ra,dec,tc)
        with np.load(source/f'strain_{det}.npz') as z:
            epoch = float(z['t0'])
        anchor = (center-epoch)*fs
        first = int(np.ceil(anchor))-peak
        delay = ((arrival-epoch)*fs-(first+peak) + native_index-start)/fs
        fp,fc = [ifo.antenna_response(ra,dec,tc,psi,mode) for mode in ('plus','cross')]
        hf = (fp*spectra[0]+fc*spectra[1])*np.exp(-2j*np.pi*freq*delay)
        low,high = config['band'][det]
        band = (freq>=low)&(freq<=high)
        if config['calibration_nodes']:
            prefix=f'recalib_{det}_'
            knots=[p[prefix+f'frequency_{i}'] for i in range(config['calibration_nodes'])]
            cal=CubicSpline(prefix,knots[0],knots[-1],len(knots))
            curve=cal.get_calibration_factor(freq[band],**p)
            hf[band]*=curve; hf[freq<low]*=curve[0]; hf[freq>high]*=curve[-1]
        with np.load(source/'psds.npz') as psds:
            psd=np.interp(freq,*psds[det].T,left=np.nan,right=np.nan)
        valid=band & np.isfinite(psd)&(psd>0)&(psd<1e-25)
        psd*= (2*np.sin(np.pi*freq/fs))**2
        ceiling=1e7*min(psd[valid])
        noise=np.where(valid,np.minimum(psd,ceiling),ceiling)*fs/(2*STRAIN_UNIT**2)
        # Undo the phase of the finite difference when assigning the additive
        # full-frame power in time. The magnitude gives the same total norm.
        strain=irfft(hf,n=n)
        whitening=2*np.sin(np.pi*freq/fs)/np.sqrt(noise)
        whitened_power=irfft(hf*whitening,n=n)**2
        full+=whitened_power
        detectors.append((strain,noise,irfft(noise),anchor,np.cumsum(whitened_power)))
    def detector_edge(cut,anchor):
        return int(np.ceil(anchor+(cut-peak)))-int(np.ceil(anchor))+peak
    def additive(cut):
        return sum(power[detector_edge(cut,anchor)-1] for _,_,_,anchor,power in detectors)
    @lru_cache(None)
    def marginal(cut):
        hh=np.zeros(2)
        for strain,noise,acf,anchor,_ in detectors:
            index=detector_edge(cut,anchor)
            for side,seg in enumerate((strain[:index],strain[index:])):
                y=np.diff(seg)
                ac=acf[:len(y)]
                inv=GS.from_acf_and_generator(ac,fft_inverse_generator(ac,noise))
                hh[side]+=np.sum(y*inv.matvec(y))
        return hh
    # Adding a measured sample cannot lower a window's marginal signal quadratic.
    low,high=2,n-2
    while high-low>1:
        middle=(low+high)//2
        a,b=marginal(middle)
        if a<b: low=middle
        else: high=middle
    candidates=[low,high]
    if v5_row is not None:
        # Each detector has a different arrival/sample offset. Enumerate the
        # finite set of distinct pairs of slices between adjacent GPS samples.
        transitions=sorted({i+np.ceil(anchor)-anchor for i in (low-1,low,high)
                            for _,_,_,anchor,_ in detectors})
        candidates.extend((left+right)/2 for left,right in zip(transitions,transitions[1:]))
    edges=[(i,marginal(i)) for i in candidates]
    cut,hh=min(edges,key=lambda choice:abs(np.diff(np.sqrt(choice[1]))[0]))
    optimal_s=(cut-peak)/fs
    if fixed_cut_s is not None:
        cut=peak+fixed_cut_s*fs
        if not 2<=cut<=n-2: raise ValueError('Fixed cut outside usable signal frame')
        hh=marginal(cut)
    cut_s=(cut-peak)/fs
    cn=np.cumsum(full)
    additive_cut=int(np.searchsorted(cn,.5*cn[-1])+1)
    scale=published_snr/np.sqrt(cn[-1])
    snrs=np.sqrt(hh)*scale
    additive_hh=marginal(additive_cut)
    candidates=[]
    for edge in {cut,additive_cut,*range(int(min(cut,additive_cut)),int(max(cut,additive_cut))+1)}:
        other=marginal(edge)
        frac=float(other[0]/sum(other)); whole=additive(edge)/cn[-1]
        candidates.append((max(abs(frac-.5),abs(whole-.5)),edge,frac,whole))
    _,compromise,frac,whole=min(candidates)
    note=dict(release_file=result_file.name,source_row=config['reference_ml_row'] if v5_row is None else v5_row,model=model,reference_frequency=ref,
              individual_equal_snr_cut_s=optimal_s,
              waveform_start=floor,template_distance_mpc=p['luminosity_distance'],
              cut_geocentric_gps=fiducial['geocent_time']+cut_s,h22_peak_relative_to_native_epoch_s=h22_peak,
              cut_relative_to_h22_peak_s=(fiducial['geocent_time']-p['geocent_time'])+cut_s-h22_peak,
              native_support_s=[t[0],t[-1]],bounds_s=[time[0],cut_s,post],
              raw_network_snr=np.sqrt(cn[-1]),published_network_snr=published_snr,
              marginal_window_snr=snrs.tolist(),fraction_of_marginal_snr_squared=(hh/sum(hh)).tolist(),
              additive_window_fraction=(np.array([additive(cut),cn[-1]-additive(cut)])/cn[-1]).tolist(),
              additive_half_snr_squared_cut_s=(additive_cut-peak)/fs,
              marginal_snr_at_additive_split=(np.sqrt(additive_hh)*scale).tolist(),
              compromise_cut_s=(compromise-peak)/fs,
              compromise_early_fraction=dict(marginal=frac,additive=whole),
              sample_rate=fs,band=config['band'])
    design_name='split_design.json' if v5_row is None else 'v5_split_design.json'
    (source/design_name).write_text(json.dumps(note,indent=2)+'\n')
    if write_plan:
        path=HERE/'windows.json'
        events=json.loads(path.read_text())
        keys=('mass_1','mass_2','chirp_mass','mass_ratio','spin_1z','spin_2z','mean_per_ano',
              'theta_jn','phase','luminosity_distance','ra','dec','psi','eccentricity','geocent_time')
        windows={}
        for idx,bounds in enumerate(((float(time[0]),cut_s),(cut_s,post))):
            windows[f'k2w{idx+1}']=dict(bounds=bounds,f_ref=ref,ecc_ml=p['eccentricity'],
                                        network_snr=float(snrs[idx]))
        if v5_row is not None:
            layout=events[event]
            for tag,w in windows.items():
                ref_window=layout['windows'][tag]
                if ref_window['bounds']!=list(w['bounds']):
                    raise ValueError('Both waveform models require the same observed data windows')
                ref_window['network_snr_by_model']={'TEOBResumS-Dali':ref_window['network_snr'],
                                                     'SEOBNRv5EHM':w['network_snr']}
            path.write_text(json.dumps(events,indent=2)+'\n')
            print(json.dumps(note,indent=2))
            return
        events[event]=dict(event=result_file.name.split('_v6EHM')[0],geocent_time=p['geocent_time'],
                           ra=p['ra'],dec=p['dec'],sampling_frequency=fs,duration=duration,
                           minimum_frequency={**{d:b[0] for d,b in config['band'].items()},'waveform':ref},
                           generation_floor_by_model=config['generation_floor_by_model'],
                           maximum_frequency={d:b[1] for d,b in config['band'].items()},
                           post_trigger_duration=post,reference_frequency=ref,ml={k:p[k] for k in keys},
                           detectors=config['detectors'],windows=windows,designs={'2':list(windows)})
        path.write_text(json.dumps(events,indent=2)+'\n')
    print(json.dumps(note,indent=2))


def verify_split(base,event):
    from sample_window import WindowLikelihood, WaveformDomainError, load_priors
    source=base/'inputs'/event
    cfg=json.loads((source/'aligned_run.json').read_text())
    design=json.loads((source/'split_design.json').read_text())
    scalefactor=design['published_network_snr']/design['raw_network_snr']
    rows={'released_ML':cfg['test_parameters']}
    if cfg['preflight_row_by_model']['SEOBNRv5EHM']!=cfg['reference_ml_row']:
        rows['v5_preflight']=cfg['preflight_parameters_by_model']['SEOBNRv5EHM']
    out={}
    for model in ('TEOBResumS-Dali','SEOBNRv5EHM'):
        layout=json.loads((HERE/'windows.json').read_text())[event]
        tags=layout.get('windows_by_model',{}).get(model,layout['designs']['2'])
        likes=[WindowLikelihood(base,event,model,tag,cfg,load_priors(source,cfg['priors']))
               for tag in tags]
        out[model]={}
        for label,point in rows.items():
            try:
                power=np.array([like.inner_products(point)[1] for like in likes])
            except WaveformDomainError as exc:
                out[model][label]={'generation_error':str(exc)}
                continue
            rho=np.sqrt(power)
            if likes[0].distance_prior is not None:
                rho*=likes[0].ref_distance/point['luminosity_distance']
            out[model][label]=dict(native_distance_snr=rho.tolist(),
                                   fraction_of_window_snr_squared=(power/power.sum()).tolist())
            if model=='SEOBNRv5EHM' and label=='v5_preflight' and (source/'v5_split_design.json').exists():
                v5=json.loads((source/'v5_split_design.json').read_text())
                out[model][label]['design_distance_snr']=(rho*v5['published_network_snr']/v5['raw_network_snr']).tolist()
            if label=='released_ML' and model=='TEOBResumS-Dali':
                out[model][label]['design_distance_snr']=(rho*scalefactor).tolist()
    (source/'production_split_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('base',type=Path);ap.add_argument('event');ap.add_argument('result_file',type=Path)
    ap.add_argument('--write-plan',action='store_true')
    ap.add_argument('--verify',action='store_true',help='Measure SNR at the fixed cuts through the live production likelihoods')
    ap.add_argument('--v5-row',type=int,help='Design v5 windows at this supported row of the same release')
    ap.add_argument('--fixed-cut-s',type=float,help='Evaluate both windows at this fixed offset from the geocentric ML time')
    a=ap.parse_args()
    if a.verify:
        verify_split(a.base,a.event)
    else:
        split_event(a.base,a.event,a.result_file,a.write_plan,a.v5_row,a.fixed_cut_s)

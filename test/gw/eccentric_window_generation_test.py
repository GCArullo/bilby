import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def test_window_splits_only_the_likelihood(monkeypatch):
    """Every window must pass the same early orbital state and full duration to EOB."""
    src = Path(__file__).resolve().parents[2] / 'examples/gw_examples/production_configs/eccentric_windows'
    monkeypatch.syspath_prepend(str(src))
    run = importlib.import_module('sample_window')
    event = json.loads((src/'windows.json').read_text())['GW230706']
    like = object.__new__(run.WindowLikelihood)
    like.params = lambda p: dict(p)
    like.distance_prior = None
    like.model = 'SEOBNRv5EHM'
    like.config = {'waveform_start': 10.}
    like.event = event
    like.fs = 2048
    like.n = round(event['duration'] * like.fs)
    like.peak_index = round((event['duration'] - event['post_trigger_duration']) * like.fs)
    like.detectors = {}
    p = dict(event['ml'], eccentricity=.5, geocent_time=0.)
    calls = []

    def generator(model, parameters, reference, fs, floor, duration, **kwargs):
        calls.append((reference, floor, duration, parameters['eccentricity']))
        t=np.arange(-30*fs,fs)/fs
        return t,run.STRAIN_UNIT*np.cos(2*np.pi*37*t),np.zeros(len(t))

    with patch('waveforms.waveform', side_effect=generator):
        for tag in ('k2w1','k2w2','k3w3'):
            like.window = event['windows'][tag]
            a,b=np.ceil(np.array(like.window['bounds'])*like.fs).astype(int)
            times=np.arange(a,b)/like.fs
            difference=np.diff(np.cos(2*np.pi*37*times))
            ifo=SimpleNamespace(time_delay_from_geocenter=lambda *args: 0.,
                                antenna_response=lambda *args: float(args[-1]=='plus'))
            inv=SimpleNamespace(matvec=lambda v: v)
            data=slice(a+like.peak_index,b+like.peak_index)
            like.detectors={'H1':(ifo,-like.peak_index/like.fs,0,data,inv,difference,None,None)}
            dh,hh=like.inner_products(p)
            np.testing.assert_allclose([dh,hh],np.full(2,np.sum(difference**2)),rtol=1e-9)

    assert all(ref == floor == 10. and duration >= 14 and ecc == .5
               for ref, floor, duration, ecc in calls), calls
    assert len(set(calls)) == 1

"""Combine independent, equal-live-point dynesty runs for one window and level."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from bilby.core.eccentricity import write_report
from bilby.core.result import ResultList, read_in_result
from bilby.core.utils import random


def merge(base, event, model, window, level, count):
    prefix = '_'.join((event, model, window, level))
    label = prefix + '_merge'
    folder = base / 'runs' / label
    folder.mkdir(parents=True, exist_ok=True)
    results, paths = [], []
    for chain in range(count):
        name = f'{prefix}_c{chain}'
        path = base / 'runs' / name
        files = [path / (name + '_result.' + ext) for ext in ('hdf5','json','json.gz')]
        files = [file for file in files if file.is_file()]
        if len(files) != 1:
            raise ValueError(f'Expected one completed result for {name}, found {files}')
        res = read_in_result(filename=str(files[0]))
        if (res.label != name or res.sampler != 'dynesty' or res._nested_samples is None or
                not len(res.posterior) or not np.isfinite(res.log_evidence)):
            raise ValueError(f'Incomplete or incompatible dynesty result {files[0]}')
        results.append(res)
        paths.append(str(files[0]))
    if len({r.sampler_kwargs['nlive'] for r in results}) != 1:
        raise ValueError('Cannot combine chains with different live-point settings')
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], 'big')
    random.seed(seed)
    combined = ResultList(results).combine(consistency_level='error')
    logz = np.array([r.log_evidence for r in results])
    evidence = logsumexp(logz) - np.log(count)
    if not np.isclose(combined.log_evidence, evidence, rtol=0, atol=1e-10):
        raise ValueError('Bilby evidence average failed verification')
    weights = np.exp(logz - logsumexp(logz))
    sizes = np.array([len(r.posterior) for r in results])
    # Each chain represents equal prior mass. Draw without replacement with
    # chain counts proportional to Z_i even when posterior file lengths differ.
    positive = weights > 0
    counts = np.minimum(sizes, np.rint(np.min(sizes[positive] / weights[positive]) * weights).astype(int))
    generator = np.random.default_rng(seed)
    combined.posterior = pd.concat([r.posterior.iloc[generator.choice(n, m, replace=False)]
                                    for r,n,m in zip(results,sizes,counts)], ignore_index=True)
    error = np.array([r.log_evidence_err for r in results])
    # Var(mean Z_i) = sum Var(Z_i) / n^2 for independent runs. To first order
    # sigma(Z_i) = Z_i sigma(log Z_i).
    combined.log_evidence_err = np.linalg.norm(weights * error) if np.all(np.isfinite(error)) else np.nan
    combined.label = label
    combined.outdir = str(folder)
    combined.meta_data = dict(combined.meta_data or {}, independent_chain_merge=dict(
        source_files=paths, evidence_weights=weights.tolist(), input_rows=sizes.tolist(),
        retained_rows=counts.tolist(), seed=seed))
    diagnostic_counts = []
    for res, path in zip(results, paths):
        audit = (res.meta_data or {}).get('eccentricity_failures', {})
        if audit.get('calls') is None:
            continue
        with np.load(Path(path).parent / audit['histogram'], allow_pickle=False) as f:
            chain_counts = f['counts']
        if int(chain_counts.sum()) != audit['calls'] or int(chain_counts[1].sum()) != audit['initialization_failures']:
            raise ValueError(f'Eccentric failure counts disagree for {res.label}')
        diagnostic_counts.append(chain_counts)
    if diagnostic_counts:
        coverage = f'{len(diagnostic_counts)} of {count} chains instrumented'
        if any('partial' in (res.meta_data or {}).get('eccentricity_failures', {}).get('coverage', '')
               for res in results):
            coverage += '; includes partially instrumented chains'
        combined.meta_data['eccentricity_failures'] = write_report(folder, label, np.sum(diagnostic_counts, axis=0), coverage)
    else:
        combined.meta_data['eccentricity_failures'] = dict(coverage='unavailable for legacy chains',
                                                           calls=None, initialization_failures=None)
    temp = folder / (label + '_partial.hdf5')
    combined.save_to_file(filename=str(temp), overwrite=True)
    check = read_in_result(filename=str(temp))
    if len(check.posterior) != counts.sum() or check.label != label:
        raise ValueError('Incomplete merged result')
    target = folder / (label + '_result.hdf5')
    os.replace(temp, target)
    print(json.dumps(dict(result=str(target), sources=count, log_evidence=evidence,
                          posterior_rows=int(len(combined.posterior)),
                          eccentricity_failures=combined.meta_data['eccentricity_failures'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('event'); p.add_argument('model'); p.add_argument('window')
    p.add_argument('level', choices=('full','half')); p.add_argument('chains', type=int)
    args = p.parse_args()
    if args.chains < 1:
        p.error('Expected at least one chain')
    merge(args.base, args.event, args.model, args.window, args.level, args.chains)

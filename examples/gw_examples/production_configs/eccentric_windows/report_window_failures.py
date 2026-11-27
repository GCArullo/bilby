"""Report final or in-progress waveform failure counts for a dispatched campaign."""
import argparse
import json
from pathlib import Path

from bilby.core.eccentricity import EccentricityDiagnostics


def chain_report(base, label):
    run = base / 'runs' / label
    final = run / (label + '_eccentricity_failures.json')
    if final.exists():
        data = json.loads(final.read_text())
        return dict(status='final', calls=data['calls'], initialization_failures=data['initialization_failures'],
                    coverage=data['coverage'], plot=str(run / data['plot']))
    shards = run / (label + '_eccentric_calls')
    if (shards / 'current').is_file():
        audit = EccentricityDiagnostics(shards / (shards / 'current').read_text().strip())
        counts = audit.counts()
        return dict(status='in progress', calls=int(counts.sum()), initialization_failures=int(counts[1].sum()),
                    coverage=audit.coverage, plot=None)
    return dict(status='no counter yet', calls=None, initialization_failures=None, plot=None)


def report(base):
    dispatch = json.loads((base / 'submit/dispatch.json').read_text())
    chains = {}
    for key, entry in dispatch.items():
        for chain in range(entry['details']['chains']):
            label = key.replace('/', '_') + f'_c{chain}'
            chains[label] = chain_report(base, label)
    counted = [r for r in chains.values() if r['calls'] is not None]
    calls = sum(r['calls'] for r in counted)
    failed = sum(r['initialization_failures'] for r in counted)
    return dict(expected_chains=len(chains), chains_with_counters=len(counted),
                completed_audits=sum(r['status']=='final' for r in chains.values()),
                calls=calls if counted else None, initialization_failures=failed if counted else None,
                initialization_fraction=failed/calls if calls else None, chains=chains)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.base), indent=2, allow_nan=False))

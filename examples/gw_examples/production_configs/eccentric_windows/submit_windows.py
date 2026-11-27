"""Build and submit ordinary Bilby window jobs on the shared CIT filesystem."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import subprocess
import sys


ALIGNED = ('SEOBNRv5EHM', 'TEOBResumS-Dali')
MODELS = (*ALIGNED, 'pyEFPE')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def cli_path(path):
    path = path.resolve()
    if not re.fullmatch(r'[/a-zA-Z0-9_.+-]+', str(path)):
        raise ValueError(f'Use a Condor-safe absolute path: {path}')
    return path


def scientific_digest(scripts, model):
    adapter = 'pyefpe_windows.py' if model == 'pyEFPE' else 'waveforms.py'
    names = ('prepare_windows.py', 'sample_window.py', 'windows.json', adapter)
    return digest(b'\n'.join(name.encode() + b':' + digest((scripts / name).read_bytes()).encode()
                             for name in names))


def ready(base, event, model, window, config, raw_cfg, scripts):
    folder = base / 'prepared' / event / config['name']
    raw_valid = (folder / 'validation.json').read_bytes()
    validation = json.loads(raw_valid)
    result = json.loads((base / 'preflight' / event / model / (window + '.json')).read_bytes())
    signatures = dict(sha256_config=digest(raw_cfg), sha256_validation=digest(raw_valid),
                      sha256_code=scientific_digest(scripts, model))
    if result.get('passed') is not True or not all(result.get(k) == v for k, v in signatures.items()):
        raise ValueError(f'Preflight failed or stale: {event}/{model}/{window}')
    for det in config['detectors']:
        key = f'{window}_{det}'
        if key not in validation or not (folder / (key + '.npz')).is_file():
            raise FileNotFoundError(f'Missing prepared data {folder}/{key}')
    return signatures


def gather(base, plan, scopes, levels, ready_only, scripts, cpus=None):
    jobs = {}
    scopes = [tuple(value.split('/')) for value in scopes]
    seen = set()
    for scope in scopes:
        if not 1 <= len(scope) <= 3 or scope[0] not in plan or (len(scope) >= 2 and scope[1] not in MODELS):
            raise ValueError(f'Invalid scope: {"/".join(scope)}')
    for event, layout in plan.items():
        if scopes and all(s[0] != event for s in scopes):
            continue
        for model in MODELS:
            if model == 'pyEFPE' and event not in ('GW200105', 'GW231224'):
                continue
            if scopes and all((event, model)[:min(2,len(s))] != s[:2] for s in scopes):
                continue
            stage = 'pyefpe' if model == 'pyEFPE' else 'aligned'
            path = base / 'inputs' / event / (stage + '_run.json')
            if not path.is_file() and model == 'pyEFPE' and event == 'GW231224':
                continue
            if not path.is_file() and ready_only:
                print(f'Pending input {path}', file=sys.stderr)
                for s in scopes:
                    if (event,model)[:min(2,len(s))] == s[:2]:
                        seen.add(s)
                continue
            raw_cfg = path.read_bytes()
            cfg = json.loads(raw_cfg)
            if cfg['name'] != stage or cfg['sampler'].get('sampler', 'dynesty') != 'dynesty':
                raise ValueError(f'Expected ordinary dynesty config for {path}')
            npar, ncpu = cfg['n_parallel'], cfg['sampler']['npool']
            if any(type(x) is not int or x < 1 for x in (npar,ncpu,cfg['sampler']['maxmcmc'])) or cfg['sampler']['nlive'] < 2:
                raise ValueError(f'Invalid sampler settings in {path}')
            windows = set(layout['windows'])
            if model == 'pyEFPE':
                eligible = cfg.get('eligible_windows', [] if event == 'GW231224' else windows)
                if not isinstance(eligible,(list,set)) or not set(eligible) <= windows:
                    raise ValueError(f'Invalid eligible_windows in {path}')
                windows = set(eligible)
            for window in sorted(windows):
                trial = (event,model,window)
                matches = {s for s in scopes if trial[:len(s)] == s}
                if scopes and not matches:
                    continue
                seen.update(matches)
                try:
                    sig = ready(base, *trial, cfg, raw_cfg, scripts)
                except (FileNotFoundError, ValueError) as exc:
                    if not ready_only:
                        raise
                    print(f'Skipping {"/".join(trial)}: {exc}', file=sys.stderr)
                    continue
                for level in levels:
                    key = '/'.join((*trial,level))
                    jobs[key] = dict(**sig, sha256_merge=digest((scripts / 'merge_windows.py').read_bytes()),
                                     chains=npar, cpus=cpus or ncpu,
                                     nlive=cfg['sampler']['nlive']//(2 if level=='half' else 1),
                                     maxmcmc=cfg['sampler']['maxmcmc'])
    if set(scopes) - seen:
        raise ValueError(f'Unknown or ineligible scope(s): {sorted(set(scopes)-seen)}')
    return jobs


def snapshot_sources(folder, source, jobs):
    snapshot = folder / 'source'
    if not snapshot.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staged = Path(temp) / 'source'
            staged.mkdir()
            inputs = sorted(source.glob('*.py')) + [source / 'windows.json']
            for path in inputs:
                shutil.copy2(path, staged / path.name)
            checks = {p.name: digest(p.read_bytes()) for p in staged.iterdir()}
            atomic_json(staged / 'sha256.json', checks)
            for p in staged.iterdir():
                p.chmod(0o444)
            staged.rename(snapshot)
    expected = json.loads((snapshot / 'sha256.json').read_bytes())
    actual = {p.name: digest(p.read_bytes()) for p in snapshot.iterdir() if p.is_file() and p.name != 'sha256.json'}
    if actual != expected:
        raise ValueError(f'Snapshot integrity check failed: {snapshot}')
    for key, job in jobs.items():
        model = key.split('/')[1]
        if (scientific_digest(snapshot, model) != job['sha256_code']
                or actual['merge_windows.py'] != job['sha256_merge']):
            raise ValueError(f'Frozen code differs from preflight: {key}')
    return snapshot


def write_dag(folder, jobs, base, source, python, nmem, container=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'logs').mkdir(exist_ok=True)
    scripts = snapshot_sources(folder, source, jobs)
    executable = '/usr/bin/apptainer' if container else python
    # Keep every library single-threaded inside each Bilby pool worker.
    threads = 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1'
    prefix = (f'exec --cleanenv --env {threads.replace(" ",",")},PYTHONUNBUFFERED=1,MPLBACKEND=Agg,'
              f'NUMBA_CACHE_DIR={base}/runtime_cache/numba,MPLCONFIGDIR={base}/runtime_cache/matplotlib '
              f'{container} /opt/conda/envs/bilby/bin/python ' if container else '')
    common = f'''universe = vanilla
executable = {executable}
initialdir = {base}
should_transfer_files = NO
request_cpus = $(cpu)
request_memory = $(mem)MB
request_disk = 512MB
accounting_group = ligo.dev.o4.cbc.pe.bilby
accounting_group_user = gregorio.carullo
+POOLS = "CIT"
requirements = (TARGET.POOL_NAME =?= "CIT") && (TARGET.FileSystemDomain =?= "ligo")
environment = "{threads} PYTHONUNBUFFERED=1"
getenv = PATH,LD_LIBRARY_PATH,LAL_DATA_PATH,TEOBRESUMS
notification = Never
log = {folder}/logs/$(tag).events
output = {folder}/logs/$(tag).$(Cluster).out
error = {folder}/logs/$(tag).$(Cluster).err
'''
    (folder / 'sample.sub').write_text(common + f'arguments = {prefix}{scripts}/sample_window.py {base} $(event) $(model) $(window) $(level) $(chain) --cpus $(cpu)\nkill_sig = SIGTERM\non_exit_remove = (ExitBySignal || ExitCode != 130)\nqueue\n')
    (folder / 'merge.sub').write_text(common + f'arguments = {prefix}{scripts}/merge_windows.py {base} $(event) $(model) $(window) $(level) $(chains)\nqueue\n')
    lines = []
    for key, detail in jobs.items():
        event, model, window, level = key.split('/')
        args = f'event="{event}" model="{model}" window="{window}" level="{level}"'
        root = '_'.join((event,model,window,level)).replace('-', '_')
        parents = []
        for chain in range(detail['chains']):
            node = f'{root}_c{chain}'
            lines += [f'JOB {node} {folder}/sample.sub',
                      f'VARS {node} {args} chain="{chain}" cpu="{detail["cpus"]}" mem="{nmem}" tag="{node}"']
            parents.append(node)
        node = root + '_merge'
        lines += [f'JOB {node} {folder}/merge.sub',
                  f'VARS {node} {args} chains="{detail["chains"]}" cpu="1" mem="8192" tag="{node}"',
                  f'PARENT {" ".join(parents)} CHILD {node}']
    atomic_json(folder / 'manifest.json', jobs)
    dag = folder / 'windows.dag'
    dag.write_text('\n'.join(lines) + '\n')
    return dag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--scope', action='append', default=[], metavar='EVENT[/MODEL[/WINDOW]]')
    p.add_argument('--level', choices=('full','half'), action='append')
    p.add_argument('--ready-only', action='store_true')
    p.add_argument('--submit', action='store_true')
    p.add_argument('--memory-mb', type=int, default=65536)
    p.add_argument('--cpus', type=int, help='Use this many single-threaded Bilby workers per chain')
    p.add_argument('--container', type=Path, help='Published TD SIF on the shared CIT filesystem')
    a = p.parse_args()
    base, repo = cli_path(a.base), cli_path(a.repo)
    scripts = repo / 'examples/gw_examples/production_configs/eccentric_windows'
    python = base / 'venv/bin/python'
    container = cli_path(a.container) if a.container else None
    if a.memory_mb <= 0 or (a.cpus is not None and a.cpus <= 0):
        p.error('Memory and CPU requests must be positive')
    if not (container or python).is_file():
        p.error('Runtime missing: supply the TD container or stage BASE/venv/bin/python')
    plan = json.loads((scripts / 'windows.json').read_bytes())
    root = base / 'submit'
    root.mkdir(exist_ok=True)
    with (root / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = gather(base, plan, a.scope, a.level or ('full','half'), a.ready_only, scripts, a.cpus)
        if container:
            for job in jobs.values():
                job['container'] = str(container)
        ledger_path = root / 'dispatch.json'
        ledger = json.loads(ledger_path.read_bytes()) if ledger_path.exists() else {}
        selected = {}
        for key, details in jobs.items():
            if key not in ledger:
                selected[key] = details
            elif ledger[key]['details'] != details:
                raise ValueError(f'Previously reserved with changed inputs or code: {key}. Use a new campaign base.')
            else:
                record = ledger[key]
                print(f'{key}: {record["status"]} in {record["bundle"]}')
        if not selected:
            print('No further validated jobs to schedule.')
            return
        fingerprint = json.dumps([selected, a.memory_mb, str(base), str(repo)], sort_keys=True).encode()
        bundle = 'ecc_' + digest(fingerprint)[:18]
        folder = root / bundle
        dag = write_dag(folder, selected, base, scripts, python, a.memory_mb, container)
        print(f'{dag}: {sum(d["chains"] for d in selected.values())} sample jobs, {len(selected)} merges.', flush=True)
        if not a.submit:
            return
        for k, d in selected.items():
            ledger[k] = dict(details=d, bundle=bundle, status='submission_pending')
        atomic_json(ledger_path, ledger)
        # A lost submit reply must never schedule the same chain a second time.
        # Preserve pending reservations until the operator reconciles this batch name.
        try:
            run = subprocess.run(['condor_submit_dag','-batch-name',bundle,str(dag)], cwd=folder,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except FileNotFoundError:
            for k in selected:
                del ledger[k]
            atomic_json(ledger_path, ledger)
            raise
        (folder / 'submission.txt').write_text(run.stdout)
        print(run.stdout, end='')
        if run.returncode:
            raise RuntimeError(f'Unconfirmed submit. Check condor_q and condor_history for JobBatchName={bundle} before releasing reservations in {ledger_path}.')
        matched = re.search(r'submitted to cluster\s+(\d+)', run.stdout, re.I)
        for k in selected:
            ledger[k].update(status='submitted', dag_cluster=int(matched.group(1)) if matched else None)
        atomic_json(ledger_path, ledger)


if __name__ == '__main__':
    main()

"""Stage matched GW170817 analyses for the CIT shared filesystem."""

import argparse
import getpass
import json
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
MODES = ("gaussian", "hyperbolic", "excise_before_whitening", "excise_after_whitening")
WIDTHS = (250, 500, 750, 1000)  # ms on each side


def config(mode, width, tag, kind):
    # For a stationary Gaussian the window is just a partition with unit variance.
    stationary = mode == "stationary"
    source = "excise_after_whitening" if stationary else mode.removeprefix("conditional_")
    text = (HERE / f"{source}.ini").read_text()
    if mode.startswith("conditional_"):
        # T1700406-v3, including the earlier bursts. Exterior L1 norm 0.09934.
        bounds = f"{495411 / 4096}, {514867 / 4096}"
        if mode == "conditional_hyperbolic":
            # At small delta, alpha peaks near m / sqrt(q) ~ 27 for this block.
            text = text.replace("name='alpha', minimum=0.001, maximum=10)",
                                "name='alpha', minimum=0.001, maximum=100)")
    else:
        bounds = f"{125.389 - width / 1000:.3f}, {125.389 + width / 1000:.3f}"
    treatment = "gaussian, sigma: 1.0, infer_sigma: False" if stationary else mode
    if source == "gaussian":
        treatment += ", infer_sigma: True"
    args = f"{{time_window: {{L1: [{bounds}]}}, window_mode: {treatment}}}"
    for key, value in (("label", f"GW170817_{kind}_{tag}"), ("outdir", "outdir"),
                       ("extra-likelihood-kwargs", args)):
        text, count = re.subn(rf"^{key} = .*", f"{key} = {value}", text, flags=re.M)
        if count != 1:
            raise ValueError(f"Expected exactly one {key}")
    text = re.sub(r"^# .*\n", "", text, flags=re.M)
    strain = "Real GWOSC strain with the L1 glitch" if kind == "real" else "Pre-injected strain"
    return f"# {strain}. The Condor worker runs Bilby Pipe locally.\n" + text


def sg_config(count, kind):
    """Add exchangeable L1 bursts to the stationary Gaussian control."""
    text = config("stationary", 250, f"sg{count}", kind)
    text = text.replace("nlive: 1024", "nlive: 2048")
    text = text.replace("gw170817_source.binary_neutron_star",
                        "gw170817_source.binary_neutron_star_sg\nconversion-function = gw170817_source.convert_bns_sg")
    fields = dict(hrss=("LogUniform", "1e-23", "1e-19"), frequency=("LogUniform", "10", "512"),
                  Q=("LogUniform", "0.1", "12"), time_offset=("Uniform", "-1", "1"),
                  phase_offset=("Uniform", "0", "2*np.pi"))
    priors = []
    for index in range(count):
        for field, (prior, lo, hi) in fields.items():
            name = f"sine_gaussian_{index}_L1_{field}"
            boundary = ", boundary='periodic'" if field == "phase_offset" else ""
            priors.append(f"    {name} = {prior}(name='{name}', minimum={lo}, maximum={hi}{boundary})")
    block = ",\n".join(priors)
    return ("# Each L1 time_offset is relative to GPS 1187008881.389. Unit Gaussian noise throughout.\n"
            + text.replace("\n}\n", f",\n{block}\n}}\n", 1))


def stage(base, real_data=False, sine_gaussians=False, conditional=False):
    kind = "real" if real_data else "injection"
    manifest = json.loads((base / "data/manifest.json").read_text())
    if real_data:
        if manifest["injection"] is not None or not manifest.get("source"):
            raise ValueError("Expected the GWOSC data manifest from prepare_data.py")
    elif manifest["injection"] != json.loads((HERE / "injection.json").read_text()):
        raise ValueError("Wrong injection parameters")
    source = base / "source"
    source.mkdir()
    for filename in ("gw170817_source.py", "gw170817_fast.py", "verify.py", "prepare_injection.py",
                     "prepare_data.py", "run_injection.py", "injection.json"):
        shutil.copy2(HERE / filename, source)
    submit = base / "submit"
    submit.mkdir()
    (submit / "logs").mkdir()
    cases = [("stationary", 250, "stationary")]
    cases.extend((mode, width, f"{mode}_{width}ms") for width in WIDTHS for mode in MODES)
    if sine_gaussians:
        cases = [("sg", count, f"sg{count}") for count in (1, 2)]
    elif conditional:
        cases = [(mode, None, mode) for mode in ("conditional_hyperbolic", "conditional_gaussian")]
    lines = []
    for mode, width, tag in cases:
        job = base / tag
        job.mkdir()
        (job / "data").symlink_to("../data", target_is_directory=True)
        ini = sg_config(width, kind) if sine_gaussians else config(mode, width, tag, kind)
        (job / "config.ini").write_text(ini)
        memory = 16384 if conditional or mode == "excise_before_whitening" else 8192
        lines.extend([f"JOB {tag} sample.sub", f'VARS {tag} tag="{tag}" mem="{memory}"'])
    (submit / f"{kind}.dag").write_text("\n".join(lines) + "\n")
    # Each worker uses the same immutable data bundle and its own checkpoint directory.
    (submit / "sample.sub").write_text(f"""universe = vanilla
executable = {sys.executable}
arguments = -B -u {source}/run_injection.py
initialdir = {base}/$(tag)
should_transfer_files = NO
request_cpus = 8
request_memory = $(mem)MB
request_disk = 2048MB
accounting_group = ligo.dev.o4.cbc.pe.bilby
accounting_group_user = {getpass.getuser()}
+POOLS = "CIT"
requirements = (TARGET.POOL_NAME =?= "CIT") && (TARGET.FileSystemDomain =?= "ligo")
environment = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg"
getenv = PATH,LD_LIBRARY_PATH,LAL_DATA_PATH
notification = Never
log = {submit}/logs/$(tag).events
output = {submit}/logs/$(tag).$(Cluster).out
error = {submit}/logs/$(tag).$(Cluster).err
kill_sig = SIGTERM
on_exit_remove = (ExitBySignal || ExitCode != 77)
queue
""")
    print(f"Staged {len(cases)} recoveries. Submit {kind}.dag from {submit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--real-data", action="store_true", help="Use GWOSC strain from prepare_data.py")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sine-gaussians", action="store_true", help="Fit one and two L1 bursts in a fresh campaign")
    group.add_argument("--conditional", action="store_true", help="Fit the L1 glitch interval given the outside strain")
    args = parser.parse_args()
    stage(args.campaign.resolve(), args.real_data, args.sine_gaussians, args.conditional)

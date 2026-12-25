"""Check the four bilby_pipe configs against the full-grid windowed likelihood."""

import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import bilby
from bilby.gw.likelihood import WindowedTimeDomainGravitationalWaveTransient as Direct
from bilby_pipe import data_analysis, data_generation, main
from bilby_pipe.utils import parse_args

from gw170817_fast import WindowedTaylorF2

HERE = Path(__file__).resolve().parent


def parse(parser, *args):
    options, unknown = parse_args(list(args), parser)
    if unknown:
        raise ValueError(f"Unrecognised options {unknown}")
    return options, unknown


def analysis_input(config, injection_parameters=None):
    parser = main.create_main_parser()
    args, unknown = parse(parser, str(config))
    run = main.MainInput(args, unknown)
    ini = run.complete_ini_file
    # A restarted Condor job already has its complete config and sampler checkpoint.
    if not Path(ini).exists():
        main.write_complete_config_file(parser, args, run)
    generation = data_generation.DataGenerationInput(*parse(data_generation.create_generation_parser(), ini))
    generation.meta_data["injection_parameters"] = injection_parameters
    generation.save_data_dump()
    dump = data_generation.DataDump.get_filename(generation.data_directory, generation.label)
    return data_analysis.DataAnalysisInput(
        *parse(data_analysis.create_analysis_parser(), ini, "--data-dump-file", dump)
    )


def build(mode):
    return analysis_input(HERE / f"{mode}.ini").get_likelihood_and_priors()


def proposals(priors):
    # Stress the wider chirp-mass interval and fast tidal phasing at low q.
    for i in range(8):
        p = priors.sample()
        spin = 0.05 if (i // 2) % 2 else -0.05
        p.update(chirp_mass=1.1968 if i % 2 else 1.1988, mass_ratio=0.125,
                 chi_1=spin, chi_2=spin, lambda_1=5000, lambda_2=5000,
                 geocent_time=1187008882.41 if i < 4 else 1187008882.45, luminosity_distance=10.)
        yield p
    for _ in range(92):
        yield priors.sample()


def check_grid(mode, likelihood, priors):
    assert isinstance(likelihood, WindowedTaylorF2) and likelihood.window_mode == mode
    assert likelihood.interferometers.start_time == 1187008756
    assert np.isfinite(likelihood.noise_log_evidence(priors))
    errors, fast, direct = [], [], []
    for p in proposals(priors):
        start = perf_counter()
        value = likelihood.log_likelihood(p)
        middle = perf_counter()
        reference = Direct.log_likelihood(likelihood, p)
        stop = perf_counter()
        fast.append(middle - start)
        direct.append(stop - middle)
        errors.append(abs(value - reference))
    dt, dt_ref = 1000 * np.median([fast, direct], axis=1)
    print(f"{mode:25} fast {dt:.2f} ms   full {dt_ref:.2f} ms   "
          f"speedup {dt_ref / dt:.1f}x   max |dlogL| {np.max(errors):.3g}", flush=True)
    if not np.all(np.array(errors) < 1e-3):
        raise ValueError("Full-grid comparison failed")


if __name__ == "__main__":
    logging.disable(logging.INFO)
    bilby.core.utils.random.seed(170817)
    original = Path.cwd()
    with TemporaryDirectory() as work:
        try:
            os.chdir(work)
            Path("data").symlink_to(HERE / "data", target_is_directory=True)
            for mode in ("hyperbolic", "gaussian", "excise_before_whitening", "excise_after_whitening"):
                check_grid(mode, *build(mode))
        finally:
            os.chdir(original)

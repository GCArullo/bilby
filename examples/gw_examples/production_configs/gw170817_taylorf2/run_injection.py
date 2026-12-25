"""Run one local Bilby Pipe analysis on real or pre-injected strain inside a CIT job."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_injection import SEED, digest
from verify import Direct, WindowedTaylorF2, analysis_input, check_grid


def check(analysis, truth):
    likelihood, priors = analysis.get_likelihood_and_priors()
    assert isinstance(likelihood, WindowedTaylorF2)
    # The real-data check evaluates the pilot point without adding any signal.
    p = truth.copy() if truth is not None else json.loads(Path(__file__).with_name("injection.json").read_text())
    if likelihood._with_sg:
        # Nonzero test bursts, used only in the full-grid comparison.
        count = int(analysis.label[-1])
        rows = [(6.44e-21, 23.5, 1.28, -0.00651, 0.93), (1.31e-21, 123., 1.03, -0.00065, 4.49)]
        for i, row in enumerate(rows[:count]):
            for field, value in zip(("hrss", "frequency", "Q", "time_offset", "phase_offset"), row):
                p[f"sine_gaussian_{i}_L1_{field}"] = value
        assert analysis.sampler_kwargs["nlive"] == 2048
    if likelihood.window_mode in ("hyperbolic", "conditional_hyperbolic"):
        p.update(alpha=0.15, delta=0.1)
    elif likelihood.noise_parameter_keys:
        p.update(sigma=10.)
    assert set(priors.non_fixed_keys) | set(priors.fixed_keys) == set(p)
    assert np.isfinite(priors.ln_prob(p))
    assert analysis.meta_data["injection_parameters"] == truth
    assert analysis.sampler_kwargs["use_ratio"] is False
    fast = likelihood.log_likelihood(p)
    reference = Direct.log_likelihood(likelihood, p)
    if not abs(fast - reference) < 1e-3:
        raise ValueError(f"Full-grid check failed at pilot point: {fast} vs {reference}")
    if likelihood.window_mode.startswith("conditional_"):
        assert likelihood._detector_likelihood_caches["L1"].window == slice(495411, 514867)
        if likelihood.window_mode == "conditional_hyperbolic":
            assert priors["alpha"].maximum == 100
        check_grid(likelihood.window_mode, likelihood, priors)
    if analysis.label.endswith("_stationary"):
        # With sigma=1 the auxiliary partition must cancel identically.
        pol = likelihood.waveform_generator.frequency_domain_strain(p.copy())
        total = 0.
        seeds = dict(zip(("H1", "L1", "V1"), np.random.SeedSequence(SEED).spawn(3)))
        for ifo in likelihood.interferometers:
            c = likelihood._detector_likelihood_caches[ifo.name]
            r = c.data - likelihood._signal_time_domain(ifo, pol, p)
            total += c.log_normalisation - np.dot(r, r) / 2 - len(r[c.window]) * np.log(2 * np.pi) / 2
            if truth is None:
                continue
            # Independent end-to-end check: removal of the recovered template
            # and the published glitch must return exactly our noise draw.
            if ifo.name == "L1":
                r = r - c.whiten(np.load("data/L1_glitch.npy"))
            white = np.random.default_rng(seeds[ifo.name]).standard_normal(len(r))
            np.testing.assert_allclose(r, white, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fast, total, rtol=0, atol=1e-3)
    print(analysis.label, "logL", fast, "error", fast - reference, "free", priors.non_fixed_keys, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base = Path("data")
    manifest = json.loads((base / "manifest.json").read_text())
    for filename, checksum in manifest["sha256"].items():
        if digest(base / filename) != checksum:
            raise ValueError(f"Changed campaign input: {filename}")
    truth = manifest["injection"]
    run = analysis_input(Path("config.ini").resolve(), truth)
    kind = "real" if truth is None else "injection"
    if not run.label.startswith(f"GW170817_{kind}_"):
        raise ValueError("Data manifest and analysis label disagree")
    if args.check:
        check(run, truth)
    else:
        print("Starting", run.label, run.sampler_kwargs, flush=True)
        run.run_sampler()

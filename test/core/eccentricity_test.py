"""Eccentric likelihood rejection accounting through worker restarts and chain merges."""
import multiprocessing

import numpy as np

from bilby.core.eccentricity import (
    EccentricityDiagnostics, evaluate_likelihood, note_waveform_failure, write_report,
)
from bilby.core.likelihood import Likelihood


class EccentricLikelihood(Likelihood):
    def log_likelihood(self, parameters):
        if parameters["eccentricity"] > .6:
            note_waveform_failure("initialization")
            return -np.inf
        if parameters["eccentricity"] > .4:
            note_waveform_failure("evolution")
            return -np.inf
        return 0.

    def noise_log_likelihood(self):
        return 0.


def evaluate(args):
    like, e, anomaly = args
    return evaluate_likelihood(like, dict(eccentricity=e, mean_anomaly=anomaly), True)


def test_workers_resume_and_merge(tmp_path):
    like = EccentricLikelihood()
    like._eccentric_diagnostics = EccentricityDiagnostics.begin(tmp_path, "a", False)
    calls = [(like, .1, 0.), (like, .7, .3), (like, .5, 6.1)]
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        pool.map(evaluate, calls)
    like._eccentric_diagnostics = EccentricityDiagnostics.begin(tmp_path, "a", True)
    evaluate((like, .8, 2 * np.pi))
    first = like._eccentric_diagnostics.counts()
    report = write_report(tmp_path, "a", first)
    assert (report["calls"], report["initialization_failures"], report["evolution_failures"]) == (4, 2, 1)
    assert report["initialization_fraction"] == .5
    assert (tmp_path / report["plot"]).is_file()

    like._eccentric_diagnostics = EccentricityDiagnostics.begin(tmp_path, "a", False)
    evaluate((like, .2, 1.))
    second = like._eccentric_diagnostics.counts()
    assert second.sum() == 1
    report = write_report(tmp_path, "ab", first + second)
    assert report["calls"] == 5
    assert report["initialization_fraction"] == .4

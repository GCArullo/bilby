"""Count completed sampler likelihood calls and plot eccentric waveform rejections."""
import json
import os
import threading
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

import numpy as np

from .utils import logger


ECCENTRICITIES = ("eccentricity", "e_ref", "e_start")
ANOMALIES = ("rel_anomaly", "mean_anomaly", "mean_per_ano", "relativistic_anomaly", "anomaly")
_OUTCOMES = ("finite", "initialization", "evolution", "waveform", "other_rejection", "exception")
_BINS = 32
# Last bin in each dimension holds missing or invalid coordinates.
_SHAPE = (len(_OUTCOMES), _BINS + 1, _BINS + 1)
_stage = ContextVar("bilby_eccentric_waveform_stage", default=None)
_worker = threading.local()


def is_eccentric_run(priors):
    return any(k in priors and getattr(priors[k], "maximum", priors[k]) != 0
               for k in ECCENTRICITIES)


def classify_waveform_error(error):
    """Only attribute a rejection to initialization when its origin identifies that stage."""
    if getattr(error, "failure_category", None) in ("initialization", "evolution", "waveform"):
        return error.failure_category
    message = str(error).lower()
    if any(term in message for term in ("initial condition", "initial angular momentum",
           "starting orbit-averaged", "reference orbit is at or above", "initial separation")):
        return "initialization"
    cause = error
    while cause is not None:
        frame = cause.__traceback__
        while frame is not None:
            if "initial_condition" in frame.tb_frame.f_code.co_filename:
                return "initialization"
            frame = frame.tb_next
        cause = cause.__cause__
    if any(term in message for term in ("backward", "cannot extend", "evolution", "integrat")):
        return "evolution"
    return "waveform"


def note_waveform_failure(category):
    """Mark the current call from the backend that knows why generation failed."""
    if _stage.get() in ("evaluating", "waveform"):
        _stage.set(category)


def current_waveform_failure():
    return _stage.get() or "waveform"


def evaluate_likelihood(likelihood, parameters, use_ratio):
    func = likelihood.log_likelihood_ratio if use_ratio else likelihood.log_likelihood
    audit = getattr(likelihood, "_eccentric_diagnostics", None)
    if not isinstance(audit, EccentricityDiagnostics):
        return func(parameters)
    token = _stage.set("evaluating")
    try:
        value = func(parameters)
    except Exception:
        audit.record(parameters, "exception")
        raise
    else:
        outcome = _stage.get()
        if outcome == "evaluating":
            rejected = not np.isfinite(value) or value == -np.finfo(float).max
            outcome = "other_rejection" if rejected else "finite"
        audit.record(parameters, outcome)
        return value
    finally:
        _stage.reset(token)


class EccentricityDiagnostics:
    """One single-writer shared file per worker; a restart appends independent shards."""

    def __init__(self, directory):
        self.directory = directory

    @classmethod
    def begin(cls, outdir, label, resume, checkpoint=None):
        base = Path(outdir).resolve() / (label + "_eccentric_calls")
        base.mkdir(parents=True, exist_ok=True)
        current = base / "current"
        if resume and current.exists():
            previous = base / current.read_text().strip()
            if not (previous / "completed").exists():
                return cls(previous)
        directory = base / uuid4().hex
        directory.mkdir()
        if resume and checkpoint and Path(checkpoint).is_file():
            (directory / "partial").touch()
        tmp = directory / "pointer.tmp"
        tmp.write_text(directory.name + "\n")
        os.replace(tmp, current)
        return cls(directory)

    @property
    def coverage(self):
        if (self.directory / "partial").exists():
            return "partial: sampling since instrumentation of a pre-existing checkpoint"
        return "instrumented sampling attempts, including repeated calls after retries"

    def record(self, parameters, outcome):
        key = (os.getpid(), self.directory)
        if getattr(_worker, "key", None) != key:
            # Memory-mapped increments survive a killed worker. Creating the
            # header off to the side keeps partial shards out of readers' globs.
            path = self.directory / uuid4().hex
            tmp = path.with_suffix(".tmp")
            cube = np.lib.format.open_memmap(tmp, mode="w+", dtype="int64", shape=_SHAPE)
            tmp.replace(path.with_suffix(".npy"))
            _worker.cube, _worker.key = cube, key
        e = next((parameters[k] for k in ECCENTRICITIES if k in parameters), np.nan)
        a = next((parameters[k] for k in ANOMALIES if k in parameters), np.nan)
        i = min(int(e * _BINS), _BINS - 1) if np.isfinite(e) and 0 <= e <= 1 else _BINS
        j = min(int((a % (2 * np.pi)) * (_BINS / (2 * np.pi))), _BINS - 1) if np.isfinite(a) else _BINS
        _worker.cube[_OUTCOMES.index(outcome), i, j] += 1

    def finish(self, outdir, label):
        report = write_report(outdir, label, self.counts(), self.coverage)
        (self.directory / "completed").touch()
        return report

    def counts(self):
        counts = np.zeros(_SHAPE, dtype=np.int64)
        for path in self.directory.glob("*.npy"):
            counts += np.load(path, allow_pickle=False)
        return counts


def write_report(outdir, label, counts, coverage="instrumented sampling attempts"):
    """Write counts, denominator-normalized maps and a machine-readable summary."""
    from matplotlib.figure import Figure

    outdir = Path(outdir)
    prefix = label + "_eccentricity_failures"
    totals = counts.sum(axis=(1, 2))
    calls = int(totals.sum())
    failures = int(totals[1])
    report = dict(
        coverage=coverage, calls=calls, initialization_failures=failures,
        denominator="Instrumented sampler likelihood evaluations; excludes prior-only rejections, "
                    "sampler-constructor checks and posterior conversion.",
        initialization_fraction=failures / calls if calls else None,
        evolution_failures=int(totals[2]), unclassified_waveform_failures=int(totals[3]),
        other_rejections=int(totals[4]), exceptions=int(totals[5]),
        outcomes=dict(zip(_OUTCOMES, map(int, totals))),
        unplotted_initialization_failures=failures - int(counts[1, :-1, :-1].sum()),
        histogram=prefix + ".npz", plot=prefix + ".png",
    )
    # Counts and report are regenerated from shards, so reprocessing never
    # adds to a previous report. Publish JSON last to mark completion.
    tmp = outdir / (prefix + "." + uuid4().hex + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, counts=counts, outcomes=_OUTCOMES,
                            eccentricity_edges=np.linspace(0, 1, _BINS + 1),
                            anomaly_edges=np.linspace(0, 2 * np.pi, _BINS + 1))
    tmp.replace(outdir / report["histogram"])
    fig = Figure(figsize=(9, 4.1), constrained_layout=True)
    all_calls = counts[:, :-1, :-1].sum(axis=0)
    ratios = np.divide(counts[1, :-1, :-1], all_calls, where=all_calls > 0,
                       out=np.full(all_calls.shape, np.nan))
    for ax, data, title in zip(fig.subplots(1, 2), (counts[1, :-1, :-1], ratios),
                               ("Initialization failures", "Fraction of attempted calls")):
        mesh = ax.pcolormesh(np.linspace(0, 1, _BINS + 1), np.linspace(0, 2 * np.pi, _BINS + 1),
                             data.T, shading="flat", vmin=0, vmax=1 if data is ratios else max(1, data.max()))
        ax.set(xlabel="Sampled eccentricity", ylabel="Sampled anomaly [rad]", title=title)
        fig.colorbar(mesh, ax=ax)
    title = f"{failures:,} initialization failures in {calls:,} recorded calls"
    if report["unplotted_initialization_failures"]:
        title += f'\n{report["unplotted_initialization_failures"]:,} failures lack valid plot coordinates'
    fig.suptitle(title)
    fig.savefig(tmp, format="png", dpi=130)
    tmp.replace(outdir / report["plot"])
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(outdir / (prefix + ".json"))
    logger.info("Eccentric waveform diagnostic: %s/%s initialization failures (%s). %s",
                failures, calls, coverage, outdir / (prefix + ".json"))
    return report

"""Recover eccentricity independently in three stretches of one simulated inspiral.

Run on the TD branch with Python, numba and dynesty >= 3. Times are detector
seconds after the orbit-averaged quadrupole frequency first reaches 20 Hz.
The Newtonian face-on quadrupole retains all eccentric orbital harmonics.
Each fit has its own midpoint eccentricity, mean anomaly, quadrupole frequency,
chirp mass and two strain quadrature coefficients. No phase is carried over a cut.
"""

import argparse
import json
from pathlib import Path

import dynesty
import lal
import matplotlib
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.linalg import solve_triangular
from scipy.stats import gaussian_kde

import bilby
from bilby.gw.likelihood.time_domain import (
    _make_likelihood_cache,
    _residuals_inner_product_from_cache,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RATE = 1024
STRAIN_UNIT = 1e-22
CHIRP_MASS = (14 * 10) ** 0.6 / 24**0.2
DISTANCE_MPC = 200
SEED = 231521
# Each interval is half-open. The broad frequency prior localizes the chirp.
WINDOWS = [(0.125, 1.500, 18, 28), (2.250, 2.875, 27, 44), (3.100, 3.365, 42, 74)]
METHOD = "gohberg-semencul"


@njit
def rates(f, e, mass):
    """Peters orbit-averaged radiation reaction, with f = 2 f_orb."""
    strength = (
        96 / 5 * np.pi ** (8 / 3) * (mass * lal.MTSUN_SI) ** (5 / 3) * f ** (8 / 3)
    )
    one_minus_e2 = 1 - e**2
    df = strength * f * (1 + 73 / 24 * e**2 + 37 / 96 * e**4) / one_minus_e2**3.5
    de = -19 / 18 * strength * e * (1 + 121 / 304 * e**2) / one_minus_e2**2.5
    return df, de, np.pi * f


@njit
def quadrupole(f, e, mean_anomaly):
    """Face-on strain proportional to d²(x+iy)²/dt² on an osculating ellipse."""
    u = mean_anomaly
    for _ in range(5):
        u -= (u - e * np.sin(u) - mean_anomaly) / (1 - e * np.cos(u))
    cos_u, sin_u = np.cos(u), np.sin(u)
    radius = 1 - e * cos_u
    beta = np.sqrt(1 - e**2)
    position = cos_u - e + 1j * beta * sin_u
    velocity = (-sin_u + 1j * beta * cos_u) / radius
    return (f / 30) ** (2 / 3) * (velocity**2 - position**2 / radius**3)


@njit
def local_basis(n, e_mid, f_mid, mass, anomaly):
    """Integrate outwards from the reference sample in both time directions."""
    basis = np.empty((n, 2))
    mid = n // 2
    for direction in (-1, 1):
        f, e, ell = f_mid, e_mid, anomaly
        step = direction / RATE
        i = mid
        while 0 <= i < n:
            if not (0 < f < RATE / 2 and 0 <= e < 0.95):
                return None
            h = quadrupole(f, e, ell)
            basis[i, 0], basis[i, 1] = h.real, h.imag
            df, de, _ = rates(f, e, mass)
            half_f, half_e = f + step * df / 2, e + step * de / 2
            if not (0 < half_f < RATE / 2 and 0 <= half_e < 0.95):
                return None
            df, de, dell = rates(half_f, half_e, mass)
            f, e, ell = f + step * df, e + step * de, ell + step * dell
            i += direction
    return basis


def generate_data():
    # Long FFT grid for a single stationary noise draw. Flatten the PSD below
    # 10 Hz to give the finite-band simulated instrument a finite DC variance.
    duration = 16
    n = duration * RATE
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    psd_file = (
        Path(bilby.__file__).parent
        / "gw/detector/noise_curves"
        / "aLIGO_ZERO_DET_high_P_psd.txt"
    )
    psd = np.interp(np.maximum(freqs, 10), *np.loadtxt(psd_file).T) / STRAIN_UNIT**2
    acf = 0.5 * RATE * np.fft.irfft(psd, n=n)
    rng = np.random.default_rng(SEED)
    noise = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * np.sqrt(RATE * psd / 2), n=n)
    t = np.arange(round(WINDOWS[-1][1] * RATE)) / RATE
    orbit = solve_ivp(
        lambda _, y: rates(y[0], y[1], CHIRP_MASS),
        (0, t[-1]),
        (20.0, 0.26, 0.71),
        t_eval=t,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    f, e, ell = orbit.y
    # The spherical projection is optimal. varpi=0.42 rad rotates its quadratures.
    amplitude = (
        2
        * (CHIRP_MASS * lal.MTSUN_SI) ** (5 / 3)
        * (30 * np.pi) ** (2 / 3)
        * lal.C_SI
        / (DISTANCE_MPC * 1e6 * lal.PC_SI * STRAIN_UNIT)
    )
    h = np.array([quadrupole(*state) for state in orbit.y.T])
    signal = amplitude * (h * np.exp(2j * 0.42)).real
    return t, f, e, ell, signal, noise[: len(t)], acf


def quadrature_posterior(basis, inverse, precision_data):
    # Independent N(0, 20²) coefficients in strain units of 1e-22 give a
    # uniform phase. Conditional on the orbit, the posterior is Gaussian.
    precision = basis.T @ inverse.matvec(basis)
    precision.flat[::3] += 1 / 20**2
    projection = basis.T @ precision_data
    return precision, projection, np.linalg.solve(precision, projection)


def fit_segment(t, f, e, ell, signal, noise, acf, i, out, nlive):
    t0, t1, flo, fhi = WINDOWS[i]
    sl = slice(round(t0 * RATE), round(t1 * RATE))
    n = sl.stop - sl.start
    mid = sl.start + n // 2
    data = signal[sl] + noise[sl]
    cache = _make_likelihood_cache(acf[:n], METHOD)
    inverse = cache.gohberg_semencul_inverse
    precision_data = inverse.matvec(data)
    truth_basis = local_basis(n, e[mid], f[mid], CHIRP_MASS, ell[mid])
    coeff, *_ = np.linalg.lstsq(truth_basis, signal[sl], rcond=None)
    residual = signal[sl] - np.dot(truth_basis, coeff)
    residual_snr = np.sqrt(_residuals_inner_product_from_cache(residual, cache, METHOD))
    assert residual_snr < 0.02, residual_snr
    snr = np.sqrt(_residuals_inner_product_from_cache(signal[sl], cache, METHOD))

    def loglike(params):
        basis = local_basis(n, *params)
        if basis is None:
            return -1e100
        precision, projection, mean = quadrature_posterior(
            basis, inverse, precision_data
        )
        return 0.5 * (projection @ mean - np.linalg.slogdet(precision)[1])

    lower = np.array([0, flo, 6, 0])
    width = np.array([0.45, fhi - flo, 10, 2 * np.pi])
    sampler = dynesty.NestedSampler(
        loglike,
        lambda u: lower + width * u,
        4,
        nlive=nlive,
        periodic=[3],
        sample="rwalk",
        rstate=np.random.default_rng(SEED + 1 + i),
    )
    sampler.run_nested(dlogz=0.1, print_progress=False)
    result = sampler.results
    samples = result.samples_equal(rstate=np.random.default_rng(SEED + 4 + i))
    np.savez_compressed(
        out / f"window_{i + 1}.npz",
        samples=result.samples,
        weights=result.importance_weights(),
        logl=result.logl,
        columns=["eccentricity", "frequency_hz", "chirp_mass_msun", "mean_anomaly_rad"],
    )
    summary = dict(
        start=t[sl.start],
        stop=sl.stop / RATE,
        reference_time=t[mid],
        true_frequency=f[mid],
        true_eccentricity=e[mid],
        snr=snr,
        numerical_residual_snr=residual_snr,
        e90=np.quantile(samples[:, 0], [0.05, 0.5, 0.95]).tolist(),
        f90=np.quantile(samples[:, 1], [0.05, 0.5, 0.95]).tolist(),
        n_effective=1 / np.sum(result.importance_weights() ** 2),
        ncall=int(result.ncall.sum()),
    )
    print(json.dumps(summary), flush=True)
    return summary


def compare_windows(strain, noise, acf, out, draws=8192):
    """Restore cross-window noise covariance when comparing local parameters.

    Draw from the product of the three window posteriors, including the
    conditional Gaussian strain coefficients. Reweight by the exact joint
    Gaussian likelihood divided by the three individual likelihoods.
    """
    rng = np.random.default_rng(SEED + 7)
    indices = [
        np.arange(round(t0 * RATE), round(t1 * RATE)) for t0, t1, _, _ in WINDOWS
    ]
    retained = np.concatenate(indices)
    covariance = acf[np.abs(retained[:, None] - retained)]
    joint_cholesky = np.linalg.cholesky(covariance)
    independent_cholesky = []
    all_residuals, local_e, local_f = [], [], []
    for i, window in enumerate(indices):
        with np.load(out / f"window_{i + 1}.npz") as result:
            chosen = rng.choice(len(result["weights"]), draws, p=result["weights"])
            params = result["samples"][chosen]
        local_e.append(params[:, 0])
        local_f.append(params[:, 1])
        data = (strain + noise)[window]
        covariance_i = acf[np.abs(window[:, None] - window)]
        chol = np.linalg.cholesky(covariance_i)
        independent_cholesky.append(chol)
        inv = _make_likelihood_cache(
            acf[: len(window)], METHOD
        ).gohberg_semencul_inverse
        precision_data = inv.matvec(data)
        residuals = np.empty((len(window), draws))
        for j, par in enumerate(params):
            basis = local_basis(len(window), *par)
            precision, _, mean = quadrature_posterior(basis, inv, precision_data)
            coeff = mean + np.linalg.solve(
                np.linalg.cholesky(precision).T, rng.standard_normal(2)
            )
            residuals[:, j] = data - np.dot(basis, coeff)
        all_residuals.append(residuals)
    # Limit memory while whitening the bank of residuals.
    log_weights = np.empty(draws)
    for start in range(0, draws, 128):
        block = slice(start, min(start + 128, draws))
        by_window = [r[:, block] for r in all_residuals]
        white = solve_triangular(joint_cholesky, np.vstack(by_window), lower=True)
        joint_norm = np.sum(white**2, axis=0)
        separate_norm = sum(
            np.sum(solve_triangular(c, r, lower=True) ** 2, axis=0)
            for c, r in zip(independent_cholesky, by_window)
        )
        log_weights[block] = 0.5 * (separate_norm - joint_norm)
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= weights.sum()
    local_e, local_f = np.array(local_e), np.array(local_f)

    # Peters' invariant: f^(2/3) g(e) is constant along a secular trajectory.
    def g(e):
        return e ** (12 / 19) / (1 - e**2) * (1 + 121 / 304 * e**2) ** (870 / 2299)

    grid = np.linspace(0, 0.99, 100001)
    e20 = np.interp(g(local_e) * (local_f / 20) ** (2 / 3), g(grid), grid)
    deltas = [local_e[0] - local_e[1], local_e[1] - local_e[2], local_e[0] - local_e[2]]

    def interval(x):
        return list(dynesty.utils.quantile(x, [0.05, 0.50, 0.95], weights=weights))

    comparison = dict(
        draws=draws,
        importance_ess=1 / np.sum(weights**2),
        delta_early_middle=interval(deltas[0]),
        delta_middle_late=interval(deltas[1]),
        delta_early_late=interval(deltas[2]),
        p_decreasing=float(weights[(deltas[0] > 0) & (deltas[1] > 0)].sum()),
        transported_e20=[interval(row) for row in e20],
    )
    np.savez_compressed(
        out / "joint.npz",
        eccentricity=local_e,
        frequency_hz=local_f,
        eccentricity_at_20_hz=e20,
        weights=weights,
    )
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    return comparison


def plot_posteriors(t, e, summaries, out):
    fig, (time_ax, local_ax, common_ax) = plt.subplots(
        1,
        3,
        figsize=(13.3, 3.8),
        gridspec_kw={"width_ratios": [1.25, 1, 1]},
        layout="constrained",
    )
    colors = ["#186884", "#b56320", "#6c478c"]
    midpoint_hz = [summary["true_frequency"] for summary in summaries]
    padding = 0.15 * (max(midpoint_hz) - min(midpoint_hz))
    local_hz_ax, common_hz_ax = local_ax.twinx(), common_ax.twinx()
    for hz_ax in (local_hz_ax, common_hz_ax):
        hz_ax.set_ylim(min(midpoint_hz) - padding, max(midpoint_hz) + padding)
        hz_ax.set_yticks(midpoint_hz, labels=[f"{f:.1f}" for f in midpoint_hz])
        hz_ax.set_ylabel("Window midpoint frequency (Hz)")
        hz_ax.spines[["left", "top", "bottom"]].set_visible(False)
        for tick, color in zip(hz_ax.yaxis.get_major_ticks(), colors):
            tick.tick2line.set_color(color)
            tick.tick2line.set_markeredgecolor(color)
            tick.label2.set_color(color)
    time_ax.plot(t, e, color="0.25", lw=1.5, label="Injected orbit")
    time_ax.set(
        title="Three disjoint windows",
        xlabel="Time since 20 Hz (s)",
        ylabel="Orbital eccentricity",
        ylim=(0.04, 0.29),
    )
    with np.load(out / "joint.npz") as joint:
        grid = np.linspace(0, 0.38, 450)
        for i, (summary, color) in enumerate(zip(summaries, colors)):
            lo, med, hi = summary["e90"]
            time_ax.axvspan(summary["start"], summary["stop"], color=color, alpha=0.10)
            time_ax.errorbar(
                summary["reference_time"],
                med,
                yerr=[[med - lo], [hi - med]],
                fmt="o",
                color=color,
                capsize=4,
            )
            with np.load(out / f"window_{i + 1}.npz") as local:
                density = gaussian_kde(
                    local["samples"][:, 0], weights=local["weights"]
                )(grid)
            local_ax.plot(grid, density, color=color, lw=2)
            density20 = gaussian_kde(
                joint["eccentricity_at_20_hz"][i], weights=joint["weights"]
            )(grid)
            common_ax.plot(grid, density20, color=color, lw=2)
            for hz_ax, pdf in ((local_hz_ax, density), (common_hz_ax, density20)):
                hz_ax.plot(
                    grid[np.argmax(pdf)], midpoint_hz[i], "o", ms=6,
                    markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.5,
                )
    local_ax.margins(y=0.16)
    local_ax.set(
        title="At each midpoint",
        xlabel="Local eccentricity",
        ylabel="Posterior density",
        xlim=(0.05, 0.285),
        ylim=(0, None),
    )
    common_ax.axvline(e[0], c="0.25", ls=":", lw=1.5, label="Injected at 20 Hz")
    common_ax.set(
        title="Transported to 20 Hz",
        xlabel="Eccentricity at 20 Hz",
        xlim=(0.17, 0.33),
        ylim=(0, None),
    )
    for ax in (time_ax, local_ax, common_ax):
        ax.spines[["top", "right"]].set_visible(False)
    time_ax.legend(frameon=False, fontsize=8.5)
    common_ax.legend(frameon=False, fontsize=8.5)
    local_hz_ax.plot([], [], "o", ms=5.5, mfc="white", mec="0.3",
                     label="Mode at midpoint frequency")
    local_hz_ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.savefig(out / "eccentricity_recovery.png", dpi=180)
    fig.savefig(out / "eccentricity_recovery.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("outdir_eccentricity"))
    parser.add_argument("--nlive", type=int, default=160)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    time, freq, ecc, mean, strain, noise, acf = generate_data()
    np.savez_compressed(
        args.outdir / "injection.npz",
        time_s=time,
        detector_strain=(strain + noise) * STRAIN_UNIT,
        signal_strain=strain * STRAIN_UNIT,
        frequency_hz=freq,
        eccentricity=ecc,
        noise_acf=acf * STRAIN_UNIT**2,
    )
    summaries = []
    for j in range(len(WINDOWS)):
        summary = fit_segment(
            time, freq, ecc, mean, strain, noise, acf, j, args.outdir, args.nlive
        )
        summaries.append(summary)
    (args.outdir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    compare_windows(strain, noise, acf, args.outdir)
    plot_posteriors(time, ecc, summaries, args.outdir)

"""Make one frozen GW170817 injection from the public PSD and T1700406-v3 frame."""

import argparse
import hashlib
import json
from pathlib import Path

import bilby
import lal
import lalframe
import numpy as np
from gwpy.timeseries import TimeSeries
from scipy.fft import irfft, rfft

from gw170817_source import binary_neutron_star
from prepare_data import DURATION, RATE, SHA256, START, resample, write_psds

HERE = Path(__file__).resolve().parent
FRAME_SHA256 = "ac80a2168f9f62472a573ee2faa2304ed2d4c6cf75a284c9768080aaefaabb15"
SEED = 170817


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def bayeswave(frame):
    if digest(frame) != FRAME_SHA256:
        raise ValueError("Expected the original T1700406-v3 frame")
    pad = 4

    def read(suffix):
        stream = lalframe.FrStreamOpen(str(frame.parent), frame.name)
        series = lalframe.FrStreamReadREAL8TimeSeries(
            stream, "L1:DCH-CLEAN_STRAIN_C02" + suffix, lal.LIGOTimeGPS(START - pad), DURATION + 2 * pad, 0
        )
        if (series.epoch != START - pad or series.deltaT != 1 / 16384 or
                len(series.data.data) != (DURATION + 2 * pad) * 16384):
            raise ValueError("Unexpected frame timing")
        return series.data.data.copy()

    glitch = read("_glitch")
    np.testing.assert_array_equal(read("") - glitch, read("_T1700406_v3"))
    return resample("L1", glitch, pad)


def prepare(directory, frame, psd):
    if digest(psd) != SHA256["PSD"]:
        raise ValueError("Expected the GWTC-1 GW170817 PSD table")
    glitch = bayeswave(frame)
    directory.mkdir(parents=True, exist_ok=False)
    write_psds(np.loadtxt(psd), directory)
    np.save(directory / "L1_glitch.npy", glitch)
    truth = json.loads((HERE / "injection.json").read_text())
    generator = bilby.gw.WaveformGenerator(
        duration=DURATION, sampling_frequency=RATE, start_time=START,
        frequency_domain_source_model=binary_neutron_star,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_neutron_star_parameters,
        waveform_arguments=dict(waveform_approximant="TaylorF2", minimum_frequency=23., maximum_frequency=2048.,
                                reference_frequency=100., pn_phase_order=7, pn_spin_order=7,
                                pn_amplitude_order=0, pn_tidal_order=12),
    )
    pol = generator.frequency_domain_strain(truth.copy())
    manifest = dict(noise_seed=SEED, injection=truth, frame_sha256=FRAME_SHA256, psd_sha256=SHA256["PSD"],
                    gps_start=START, sampling_frequency=RATE, duration=DURATION, detectors={})
    for name, seed in zip(("H1", "L1", "V1"), np.random.SeedSequence(SEED).spawn(3)):
        ifo = bilby.gw.detector.get_empty_interferometer(name)
        ifo.set_strain_data_from_zero_noise(sampling_frequency=RATE, duration=DURATION, start_time=START)
        ifo.minimum_frequency, ifo.maximum_frequency = 23., RATE / 2
        f = generator.frequency_array
        response = ifo.get_detector_response(pol, truth, frequencies=f)
        signal = irfft(response) * RATE
        # Invert the exact full-rank whitener, including DC and Nyquist.
        freq, power = np.loadtxt(directory / f"{name}_psd.txt").T
        np.testing.assert_array_equal(freq, f[f >= 23])
        spectrum = np.r_[np.full(23 * DURATION, 10 * max(power)), power]
        scale = np.sqrt(RATE * spectrum / 2)
        white = np.random.default_rng(seed).standard_normal(DURATION * RATE)
        noise = irfft(rfft(white) * scale)
        np.testing.assert_allclose(irfft(rfft(noise) / scale), white, atol=1e-9, rtol=0)
        strain = noise + signal
        if name == "L1":
            strain += glitch
        if not np.isfinite(strain).all():
            raise ValueError(f"Invalid injection for {name}")
        TimeSeries(strain, sample_rate=RATE, t0=START, name=name).write(
            str(directory / f"{name}.hdf5"), format="hdf5"
        )
        info = dict(white_noise_std=float(np.std(white)), bns_snr=float(np.linalg.norm(irfft(rfft(signal) / scale))))
        if name == "L1":
            wg = irfft(rfft(glitch) / scale)
            info.update(glitch_norm=float(np.linalg.norm(wg)), glitch_peak_gps=START + int(np.argmax(abs(wg))) / RATE)
        manifest["detectors"][name] = info
    manifest["sha256"] = {p.name: digest(p) for p in sorted(directory.iterdir())}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["detectors"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("frame", type=Path)
    parser.add_argument("psd", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.frame, args.psd)

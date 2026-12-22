"""Prepare the public, glitch-containing GWTC-1 strain and matching PSDs."""

import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import h5py
import lal
import numpy as np
from gwpy.timeseries import TimeSeries
from scipy.signal.windows import tukey


GWOSC = "https://gwosc.org/eventapi/json/GWTC-1-confident/GW170817/v3/"
PSD = "https://dcc.ligo.org/public/0158/P1900011/001/GWTC1_GW170817_PSDs.dat"
SHA256 = {
    "H1": "4ed6cfb61ca925262a91e324465f3c55a5b1411a9f1f521f8e2bdbce961ea7a3",
    "L1": "99c0a440512bc6261433ce1491130044387257f47e8738a51f6a6ea8562ca15f",
    "V1": "dbe8c0fcb1388d463ca7849cb6859426400616c2cf0a2a3008d6e593422e4ec0",
    "PSD": "93460c6113ac594e43cd01ce91c695108aaf0031bc1e05648cc090214b23578a",
}
START, DURATION, RATE = 1187008756, 128, 4096


def fetch(url, key):
    path = Path("data") / url.rsplit("/", 1)[1]
    if not path.exists():
        print("Downloading", url, flush=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=180) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256[key]:
        raise ValueError(f"Unexpected SHA256 for {path}. Check the release before proceeding.")
    return path


def strain(ifo):
    name = f"{ifo[0]}-{ifo}_GWOSC_16KHZ_R1-1187006835-4096.hdf5"
    # Resample before cropping so filter transients stay outside the segment.
    pad = 4
    with h5py.File(fetch(GWOSC + name, ifo)) as f:
        x = f["strain/Strain"]
        begin = START - int(x.attrs["Xstart"])
        if x.attrs["Xspacing"] != 1 / 16384 or f["meta/Detector"][()].decode() != ifo:
            raise ValueError(f"Unexpected GWOSC metadata for {ifo}")
        flags = f["quality/simple"]
        names = list(flags["DQShortnames"][:])
        bits = sum(1 << names.index(k) for k in (b"DATA", b"CBC_CAT1", b"CBC_CAT2"))
        dq = flags["DQmask"][begin:begin + DURATION]
        if len(dq) != DURATION or not np.all((dq & bits) == bits):
            raise ValueError(f"Failed CBC data quality check for {ifo}")
        raw = x[(begin - pad) * 16384:(begin + DURATION + pad) * 16384]
    if len(raw) != (DURATION + 2 * pad) * 16384 or not np.isfinite(raw).all():
        raise ValueError(f"Missing data in {ifo}")
    return resample(ifo, raw, pad)


def resample(ifo, raw, pad):
    ts = lal.CreateREAL8TimeSeries(ifo, START - pad, 0, 1 / 16384, lal.StrainUnit, len(raw))
    ts.data.data[:] = raw
    lal.ResampleREAL8TimeSeries(ts, 1 / RATE)
    y = ts.data.data[pad * RATE:(pad + DURATION) * RATE]
    # Apply the taper once. The matching Bilby Pipe config sets tukey-roll-off to zero.
    return y * tukey(len(y), alpha=1 / DURATION)


def write_psds(spectrum, directory):
    freq = np.arange(23 * DURATION, RATE * DURATION // 2) / DURATION
    np.testing.assert_allclose(spectrum[:, 0], freq, atol=6e-7, rtol=0)
    for column, ifo in enumerate(("H1", "L1", "V1"), 1):
        p = spectrum[:, column]
        if not np.all(np.isfinite(p) & (p > 0)):
            raise ValueError(f"Invalid {ifo} PSD")
        # The release stops one bin short of Nyquist.
        grid = np.column_stack((np.r_[freq, RATE / 2], np.r_[p, p[-1]]))
        np.savetxt(directory / f"{ifo}_psd.txt", grid, fmt=["%.8f", "%.10e"])


def write_manifest(directory):
    files = [directory / f"{ifo}{suffix}" for ifo in ("H1", "L1", "V1") for suffix in (".hdf5", "_psd.txt")]
    manifest = dict(source=GWOSC, source_sha256=SHA256, injection=None,
                    gps_start=START, sampling_frequency=RATE, duration=DURATION,
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    write_psds(np.loadtxt(fetch(PSD, "PSD")), Path("data"))
    for ifo in ("H1", "L1", "V1"):
        y = strain(ifo)
        TimeSeries(y, sample_rate=RATE, t0=START, name=ifo).write(
            f"data/{ifo}.hdf5", format="hdf5", overwrite=True
        )
        print(f"{ifo}  {len(y)} samples starting at GPS {START}")
    write_manifest(Path("data"))

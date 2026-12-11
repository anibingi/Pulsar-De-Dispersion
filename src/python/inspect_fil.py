#!/usr/bin/env python3
"""SIGPROC filterbank reader and header inspector.

This module is both a CLI (prints the header of a .fil file) and the reader library the
pipeline imports. It has no dependency beyond NumPy and supports 1/2/4/8/16/32-bit data.

Usage:
    python src/python/inspect_fil.py data/raw/GBT_Lband_PSR.fil
    python src/python/inspect_fil.py data/raw/GBT_Lband_PSR.fil --stats
    python src/python/inspect_fil.py data/raw/GBT_Lband_PSR.fil --your   # cross-check with `your`
"""
from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

INT_KEYS = {
    "telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric", "nbits",
    "nsamples", "nchans", "nifs", "nbeams", "ibeam",
}
DOUBLE_KEYS = {
    "tstart", "tsamp", "fch1", "foff", "refdm", "az_start", "za_start", "src_raj",
    "src_dej", "period", "refrm",
}
STRING_KEYS = {"source_name", "rawdatafile"}
CHAR_KEYS = {"signed"}

TELESCOPES = {
    0: "Fake", 1: "Arecibo", 2: "Ooty", 3: "Nancay", 4: "Parkes", 5: "Jodrell",
    6: "GBT", 7: "GMRT", 8: "Effelsberg", 9: "ATA", 10: "SRT", 11: "LOFAR", 12: "VLA",
    20: "CHIME", 64: "MeerKAT", 65: "KAT-7",
}
MACHINES = {
    0: "FAKE", 1: "PSPM", 2: "WAPP", 3: "AOFTM", 4: "BPP", 5: "OOTY", 6: "SCAMP",
    7: "GMRTFB", 8: "PULSAR2000", 9: "PARSPEC", 10: "BPSR", 11: "COBALT", 14: "GMRTNEW",
    20: "CHIME", 64: "KAT", 65: "KAT-DC2",
}


@dataclass
class FilHeader:
    path: Path
    header_bytes: int
    values: dict = field(default_factory=dict)

    # convenient typed accessors -------------------------------------------------
    @property
    def nchans(self) -> int:
        return int(self.values["nchans"])

    @property
    def nbits(self) -> int:
        return int(self.values["nbits"])

    @property
    def nifs(self) -> int:
        return int(self.values.get("nifs", 1))

    @property
    def tsamp(self) -> float:
        return float(self.values["tsamp"])

    @property
    def fch1(self) -> float:
        return float(self.values["fch1"])

    @property
    def foff(self) -> float:
        return float(self.values["foff"])

    @property
    def tstart(self) -> float:
        return float(self.values.get("tstart", 0.0))

    @property
    def source_name(self) -> str:
        return str(self.values.get("source_name", "unknown")).strip()

    @property
    def telescope(self) -> str:
        tid = int(self.values.get("telescope_id", -1))
        return TELESCOPES.get(tid, f"id={tid}")

    @property
    def machine(self) -> str:
        mid = int(self.values.get("machine_id", -1))
        return MACHINES.get(mid, f"id={mid}")

    @property
    def data_bytes(self) -> int:
        return self.path.stat().st_size - self.header_bytes

    @property
    def nsamples(self) -> int:
        """Number of complete time samples actually present in the file."""
        bits_per_sample = self.nbits * self.nchans * self.nifs
        return (self.data_bytes * 8) // bits_per_sample

    @property
    def duration(self) -> float:
        return self.nsamples * self.tsamp

    @property
    def freqs(self) -> np.ndarray:
        """Channel centre frequencies (MHz) in file order."""
        return self.fch1 + self.foff * np.arange(self.nchans, dtype=np.float64)

    @property
    def is_signed(self) -> bool:
        return bool(self.values.get("signed", 0))


def _read_string(fh) -> str:
    raw = fh.read(4)
    if len(raw) < 4:
        raise EOFError("truncated SIGPROC header")
    (n,) = struct.unpack("<i", raw)
    if not 0 < n < 4096:
        raise ValueError(f"implausible SIGPROC string length {n}; not a filterbank file?")
    return fh.read(n).decode("ascii", errors="replace")


def read_header(path: str | Path) -> FilHeader:
    """Parse a SIGPROC header (keyword/value pairs between HEADER_START and HEADER_END)."""
    path = Path(path)
    values: dict = {}
    with open(path, "rb") as fh:
        if _read_string(fh) != "HEADER_START":
            raise ValueError(f"{path} does not start with HEADER_START")
        while True:
            key = _read_string(fh)
            if key == "HEADER_END":
                break
            if key in INT_KEYS:
                values[key] = struct.unpack("<i", fh.read(4))[0]
            elif key in DOUBLE_KEYS:
                values[key] = struct.unpack("<d", fh.read(8))[0]
            elif key in STRING_KEYS:
                values[key] = _read_string(fh)
            elif key in CHAR_KEYS:
                values[key] = struct.unpack("<b", fh.read(1))[0]
            elif key == "FREQUENCY_START":
                # optional explicit channel table: fchannel <double> ... FREQUENCY_END
                chans = []
                while True:
                    sub = _read_string(fh)
                    if sub == "FREQUENCY_END":
                        break
                    if sub == "fchannel":
                        chans.append(struct.unpack("<d", fh.read(8))[0])
                    else:
                        raise ValueError(f"unexpected key {sub!r} inside frequency table")
                values["fchannel"] = chans
                if chans:
                    values.setdefault("fch1", chans[0])
                    if len(chans) > 1:
                        values.setdefault("foff", chans[1] - chans[0])
            else:
                raise ValueError(f"unknown SIGPROC header key {key!r}")
        header_bytes = fh.tell()
    for req in ("nchans", "nbits", "tsamp", "fch1", "foff"):
        if req not in values:
            raise ValueError(f"header is missing required key {req!r}")
    return FilHeader(path=path, header_bytes=header_bytes, values=values)


def _unpack_subbyte(raw: np.ndarray, nbits: int) -> np.ndarray:
    """Unpack 1/2/4-bit samples; SIGPROC stores the earliest sample in the low bits."""
    per_byte = 8 // nbits
    mask = (1 << nbits) - 1
    shifts = np.arange(per_byte, dtype=np.uint8) * nbits
    out = (raw[:, None] >> shifts[None, :]) & mask
    return out.reshape(-1)


def read_filterbank(
    path: str | Path,
    start_sample: int = 0,
    nsamples: int | None = None,
    header: FilHeader | None = None,
) -> tuple[FilHeader, np.ndarray]:
    """Read data as float32 array shaped (nchans, nsamples), channel-major, file channel order.

    If nifs > 1, the IFs are summed to total intensity.
    """
    hdr = header or read_header(path)
    nchan, nbits, nifs = hdr.nchans, hdr.nbits, hdr.nifs
    total = hdr.nsamples
    start_sample = max(0, int(start_sample))
    if start_sample >= total:
        raise ValueError(f"start_sample {start_sample} beyond end of file ({total} samples)")
    n = total - start_sample if nsamples is None else min(int(nsamples), total - start_sample)

    vals_per_spectrum = nchan * nifs
    if nbits in (1, 2, 4):
        # keep reads byte-aligned: (vals_per_spectrum * nbits) bits per spectrum
        bits_per_spec = vals_per_spectrum * nbits
        if bits_per_spec % 8:
            raise ValueError("sub-byte data whose spectra are not byte aligned is unsupported")
        bytes_per_spec = bits_per_spec // 8
        with open(hdr.path, "rb") as fh:
            fh.seek(hdr.header_bytes + start_sample * bytes_per_spec)
            raw = np.fromfile(fh, dtype=np.uint8, count=n * bytes_per_spec)
        flat = _unpack_subbyte(raw, nbits).astype(np.float32)
    else:
        if nbits == 8:
            dtype = np.int8 if hdr.is_signed else np.uint8
        elif nbits == 16:
            dtype = np.uint16
        elif nbits == 32:
            dtype = np.float32
        else:
            raise ValueError(f"unsupported nbits={nbits}")
        itemsize = np.dtype(dtype).itemsize
        with open(hdr.path, "rb") as fh:
            fh.seek(hdr.header_bytes + start_sample * vals_per_spectrum * itemsize)
            flat = np.fromfile(fh, dtype=dtype, count=n * vals_per_spectrum).astype(np.float32)

    n = flat.size // vals_per_spectrum
    block = flat[: n * vals_per_spectrum].reshape(n, nifs, nchan)
    spec = block.sum(axis=1) if nifs > 1 else block[:, 0, :]
    data = np.ascontiguousarray(spec.T)  # (nchan, nsamp)
    return hdr, data


def ra_dec_strings(hdr: FilHeader) -> tuple[str, str]:
    """SIGPROC encodes RA as hhmmss.s and Dec as ddmmss.s doubles."""
    def fmt(v: float, is_ra: bool) -> str:
        sign = "-" if v < 0 else ("" if is_ra else "+")
        v = abs(v)
        a = int(v // 10000)
        b = int((v - a * 10000) // 100)
        c = v - a * 10000 - b * 100
        return f"{sign}{a:02d}:{b:02d}:{c:07.4f}"
    ra = hdr.values.get("src_raj")
    dec = hdr.values.get("src_dej")
    return (fmt(ra, True) if ra is not None else "n/a", fmt(dec, False) if dec is not None else "n/a")


def print_header(hdr: FilHeader) -> None:
    f = hdr.freqs
    ra, dec = ra_dec_strings(hdr)
    bw = abs(hdr.foff) * hdr.nchans
    rows = [
        ("File", str(hdr.path)),
        ("File size", f"{hdr.path.stat().st_size / 1e6:.2f} MB (header {hdr.header_bytes} B)"),
        ("Source", hdr.source_name),
        ("Telescope / backend", f"{hdr.telescope} / {hdr.machine}"),
        ("RA / Dec (J2000)", f"{ra}  {dec}"),
        ("MJD start", f"{hdr.tstart:.8f}"),
        ("Sample time", f"{hdr.tsamp * 1e6:.3f} us"),
        ("Samples", f"{hdr.nsamples:,}"
            + (f"  (header says {hdr.values['nsamples']:,})" if "nsamples" in hdr.values else "")),
        ("Duration", f"{hdr.duration:.3f} s"),
        ("Bits / IFs", f"{hdr.nbits} / {hdr.nifs}"),
        ("Channels", f"{hdr.nchans}"),
        ("fch1 / foff", f"{hdr.fch1:.4f} MHz / {hdr.foff:+.6f} MHz"),
        ("Band", f"{f.min():.3f} - {f.max():.3f} MHz  (BW {bw:.2f} MHz, centre {f.mean():.3f} MHz)"),
    ]
    k = 4.148808e3
    dt_per_dm = k * (f.min() ** -2 - f.max() ** -2)
    rows.append(("Dispersion sweep", f"{dt_per_dm * 1e3:.4f} ms per unit DM across band "
                                     f"({dt_per_dm / hdr.tsamp:.3f} samples)"))
    width = max(len(r[0]) for r in rows)
    print("=" * 72)
    print(" SIGPROC filterbank header")
    print("=" * 72)
    for key, val in rows:
        print(f" {key:<{width}} : {val}")
    other = {k_: v for k_, v in hdr.values.items()
             if k_ not in {"source_name", "telescope_id", "machine_id", "src_raj", "src_dej", "tstart",
                           "tsamp", "nsamples", "nbits", "nifs", "nchans", "fch1", "foff", "fchannel"}}
    if other:
        print("-" * 72)
        for key, val in sorted(other.items()):
            print(f" {key:<{width}} : {val}")
    print("=" * 72)


def print_stats(hdr: FilHeader, seconds: float = 5.0) -> None:
    n = min(hdr.nsamples, max(1, int(seconds / hdr.tsamp)))
    _, data = read_filterbank(hdr.path, 0, n, header=hdr)
    print(f" Data statistics over first {n * hdr.tsamp:.2f} s ({n} samples):")
    print(f"   global mean {data.mean():.3f}  std {data.std():.3f}  min {data.min():.1f}  max {data.max():.1f}")
    ch_std = data.std(axis=1)
    dead = np.where(ch_std == 0)[0]
    med = np.median(ch_std[ch_std > 0]) if np.any(ch_std > 0) else 0.0
    hot = np.where(ch_std > 5 * med)[0] if med > 0 else np.array([], dtype=int)
    print(f"   zero-variance channels: {dead.tolist() if dead.size else 'none'}")
    print(f"   high-variance (>5x median) channels: {hot.tolist() if hot.size else 'none'}")


def cross_check_with_your(path: Path, hdr: FilHeader) -> None:
    try:
        from your import Your  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f" [your] not available ({exc}); install with `pip install your`")
        return
    y = Your(str(path))
    yh = y.your_header
    checks = [
        ("nchans", hdr.nchans, yh.nchans),
        ("nbits", hdr.nbits, yh.nbits),
        ("tsamp", hdr.tsamp, yh.tsamp),
        ("fch1", hdr.fch1, yh.fch1),
        ("foff", hdr.foff, yh.foff),
        ("nsamples", hdr.nsamples, yh.nspectra),
    ]
    print(" Cross-check against `your`:")
    for name, ours, theirs in checks:
        ok = np.isclose(float(ours), float(theirs))
        print(f"   {name:<9} ours={ours!s:<18} your={theirs!s:<18} {'OK' if ok else 'MISMATCH'}")
    n = min(256, hdr.nsamples)
    ours = read_filterbank(path, 0, n, header=hdr)[1]
    theirs = y.get_data(nstart=0, nsamp=n).astype(np.float32)  # (nsamp, nchan)
    if theirs.ndim == 3:
        theirs = theirs[:, 0, :]
    same = np.allclose(ours, theirs.T)
    print(f"   first {n} spectra identical: {'OK' if same else 'MISMATCH'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filterbank", type=Path)
    ap.add_argument("--stats", action="store_true", help="also print data statistics")
    ap.add_argument("--your", action="store_true", help="cross-check parsing with the `your` package")
    args = ap.parse_args(argv)
    if not args.filterbank.exists():
        print(f"error: {args.filterbank} not found (run fetch_data.py first)", file=sys.stderr)
        return 1
    hdr = read_header(args.filterbank)
    print_header(hdr)
    if args.stats:
        print_stats(hdr)
    if args.your:
        cross_check_with_your(args.filterbank, hdr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

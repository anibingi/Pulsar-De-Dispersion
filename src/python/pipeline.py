#!/usr/bin/env python3
"""Reference pulsar pipeline: RFI cleaning, de-dispersion, periodicity search, folding.

Stages
------
1. Read the SIGPROC filterbank, order channels high->low frequency, normalise each channel
   (median / MAD), flag bad channels and clip impulsive outliers.
2. Zero-DM filter: subtract the across-channel mean of every time sample.
3. Coarse DM search: incoherently de-disperse at each trial DM (Numba kernel), FFT the
   series, de-redden, harmonic-sum (1..16) and record the strongest candidates.
   Candidates are scored against the DM=0 (undispersed) spectrum to reject RFI.
4. Refine the period by folding (chi^2 maximisation) and resolve sub-harmonics.
5. Fine DM curve: per-channel pre-folding + phase rotation gives folded S/N vs DM.
6. Final fold at the best DM, detection plot (PNG), JSON results, and a downsampled
   slice of the data for the browser visualiser (web_slice.bin + web_meta.json).

Usage:
    python src/python/pipeline.py data/raw/GBT_Lband_PSR.fil
    python src/python/pipeline.py data/raw/GBT_Lband_PSR.fil --dm-max 150 --no-zero-dm
    python src/python/pipeline.py data/raw/GBT_Lband_PSR.fil --dm 62.0 --period 0.0042
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import scipy.fft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_fil import FilHeader, read_filterbank, read_header  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
K_DM = 4.148808e3  # s MHz^2 pc^-1 cm^3
SNR_WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)  # shared with C++ / JS kernels
FINE_BINS_PER_BIN = 16

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # noqa: BLE001  (numba missing or incompatible)
    HAVE_NUMBA = False


# ----------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------
if HAVE_NUMBA:

    @njit(parallel=True, fastmath=True, cache=True)
    def _dedisperse_numba(data, delays, nout):
        nchan = data.shape[0]
        out = np.zeros(nout, dtype=np.float32)
        block = 8192
        nblk = (nout + block - 1) // block
        for b in prange(nblk):
            i0 = b * block
            i1 = min(i0 + block, nout)
            for c in range(nchan):
                d = delays[c]
                for i in range(i0, i1):
                    out[i] += data[c, i + d]
        return out

    @njit(parallel=True, cache=True)
    def _zero_dm_numba(data, good):
        nchan, nsamp = data.shape
        ngood = 0
        for c in range(nchan):
            if good[c]:
                ngood += 1
        if ngood == 0:
            return
        for i in prange(nsamp):
            s = 0.0
            for c in range(nchan):
                if good[c]:
                    s += data[c, i]
            m = s / ngood
            for c in range(nchan):
                if good[c]:
                    data[c, i] -= m


def dedisperse(data: np.ndarray, delays: np.ndarray, nout: int) -> np.ndarray:
    """s[i] = sum_c data[c, i + delays[c]] for i < nout."""
    delays = np.ascontiguousarray(delays, dtype=np.int64)
    if HAVE_NUMBA:
        return _dedisperse_numba(data, delays, nout)
    out = np.zeros(nout, dtype=np.float32)
    for c in range(data.shape[0]):
        d = delays[c]
        out += data[c, d:d + nout]
    return out


def zero_dm_filter(data: np.ndarray, good: np.ndarray) -> None:
    """In place: subtract the mean over good channels from every time sample."""
    if HAVE_NUMBA:
        _zero_dm_numba(data, good.astype(np.bool_))
        return
    if not good.any():
        return
    mean = data[good].mean(axis=0)
    data[good] -= mean[None, :]


def delay_seconds(freqs: np.ndarray, dm: float) -> np.ndarray:
    fref = freqs.max()
    return K_DM * dm * (freqs ** -2.0 - fref ** -2.0)


def delay_samples(freqs: np.ndarray, dm: float, tsamp: float) -> np.ndarray:
    return np.round(delay_seconds(freqs, dm) / tsamp).astype(np.int64)


def fold(series: np.ndarray, tsamp: float, period: float, nbins: int):
    """Fold a time series. Returns (profile of per-bin means, counts)."""
    n = series.size
    phase = np.mod(np.arange(n, dtype=np.float64) * (tsamp / period), 1.0)
    bins = np.minimum((phase * nbins).astype(np.int64), nbins - 1)
    cnt = np.bincount(bins, minlength=nbins).astype(np.float64)
    tot = np.bincount(bins, weights=series, minlength=nbins)
    prof = np.divide(tot, cnt, out=np.zeros(nbins), where=cnt > 0)
    return prof, cnt


def profile_chi2(prof: np.ndarray, cnt: np.ndarray, var: float) -> float:
    w = cnt.sum()
    if w <= 0 or var <= 0:
        return 0.0
    mean = (prof * cnt).sum() / w
    return float(((prof - mean) ** 2 * cnt).sum() / var)


def profile_snr(p: np.ndarray) -> float:
    """Best circular boxcar S/N with a robust (median/MAD) noise estimate.

    Identical definition in dedisperse.cpp and app.js.
    """
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    med = np.median(p)
    sig = 1.4826 * np.median(np.abs(p - med))
    if not sig > 0:
        sig = p.std()
    if not sig > 0:
        return 0.0
    q = p - med
    best = 0.0
    for w in SNR_WIDTHS:
        if w > max(1, n // 4):
            break
        ext = np.concatenate([q, q[:w]])
        cs = np.concatenate([[0.0], np.cumsum(ext)])
        s = cs[w:w + n] - cs[:n]
        best = max(best, float(s.max()) / (sig * math.sqrt(w)))
    return best


def nbins_for(period: float, tsamp: float, lo: int = 16, hi: int = 128) -> int:
    n = 2 ** int(math.floor(math.log2(max(period / tsamp, 1.0))))
    return int(min(hi, max(lo, n)))


# ----------------------------------------------------------------------------------------
# Pre-processing
# ----------------------------------------------------------------------------------------
@dataclass
class Prepared:
    data: np.ndarray          # (nchan, nsamp) float32 normalised, NOT zero-DM filtered
    data_zdm: np.ndarray      # same, zero-DM filtered (or alias of data if disabled)
    freqs: np.ndarray         # MHz, descending
    tsamp: float
    good: np.ndarray          # bool per channel
    tscrunch: int


def prepare(hdr: FilHeader, args) -> Prepared:
    nmax = None
    if args.max_seconds:
        nmax = int(args.max_seconds / hdr.tsamp)
    t0 = time.time()
    _, data = read_filterbank(hdr.path, 0, nmax, header=hdr)
    freqs = hdr.freqs.copy()
    print(f"[read] {data.shape[0]} chans x {data.shape[1]:,} samples "
          f"({data.nbytes / 1e6:.0f} MB float32) in {time.time() - t0:.1f} s")

    if freqs[0] < freqs[-1]:  # make channel 0 the highest frequency
        data = np.ascontiguousarray(data[::-1])
        freqs = freqs[::-1].copy()

    tsamp = hdr.tsamp
    f = max(1, int(args.tscrunch))
    if f > 1:
        n = data.shape[1] // f * f
        data = np.ascontiguousarray(data[:, :n].reshape(data.shape[0], -1, f).mean(axis=2, dtype=np.float32))
        tsamp *= f
        print(f"[read] time-scrunched x{f}: tsamp = {tsamp * 1e6:.2f} us, {data.shape[1]:,} samples")

    # Robust per-channel statistics from a subsample. The scale is a sigma-clipped standard
    # deviation rather than a MAD: low-bit (2/4-bit) data are coarsely quantised and the MAD
    # of integer-valued samples jumps between levels, while the clipped std varies smoothly.
    step = max(1, data.shape[1] // 262144)
    sub = data[:, ::step].astype(np.float64)
    med = np.median(sub, axis=1)
    std = sub.std(axis=1)
    scale = std.copy()
    for _ in range(3):
        keep = np.abs(sub - med[:, None]) < 4.0 * np.maximum(scale, 1e-12)[:, None]
        cnt = keep.sum(axis=1)
        mean_k = np.where(cnt > 0, (sub * keep).sum(axis=1) / np.maximum(cnt, 1), med)
        var_k = (((sub - mean_k[:, None]) ** 2) * keep).sum(axis=1) / np.maximum(cnt - 1, 1)
        scale = np.sqrt(var_k)
        med = mean_k
    del sub
    dead = ~(np.isfinite(scale) & (scale > 0))
    good = ~dead

    # non-Gaussian channels: raw std >> clipped std means impulsive / bursty RFI
    ratio = np.where(good, std / np.where(scale > 0, scale, 1.0), 0.0)
    if good.sum() > 4:
        r = ratio[good]
        r_med = np.median(r)
        r_mad = 1.4826 * np.median(np.abs(r - r_med))
        good &= ratio <= r_med + args.chan_sigma * max(r_mad, 0.05 * r_med)
        # bandpass-power outliers relative to neighbouring channels
        from scipy.ndimage import median_filter

        s = np.log(np.where(scale > 0, scale, 1.0))
        smooth = median_filter(s, size=min(15, max(3, len(s) // 8) | 1), mode="nearest")
        resid = s - smooth
        rr = resid[good]
        rmad = 1.4826 * np.median(np.abs(rr - np.median(rr))) if rr.size else 0.0
        good &= np.abs(resid) <= args.chan_sigma * max(rmad, 0.05)
    if good.sum() < 0.5 * len(good):
        print(f"[rfi] warning: statistical flagging would remove {int((~good).sum())} channels; "
              f"keeping only the zero-variance flags")
        good = ~dead

    data -= med.astype(np.float32)[:, None]
    data /= np.where(good, scale, 1.0).astype(np.float32)[:, None]
    data[~good] = 0.0
    np.clip(data, -args.clip, args.clip, out=data)
    bad = np.where(~good)[0]
    print(f"[rfi] flagged {bad.size}/{len(good)} channels: {bad.tolist()}")
    print(f"[rfi] clipped samples beyond +/-{args.clip} sigma")

    if args.no_zero_dm:
        data_zdm = data
        print("[rfi] zero-DM filter disabled")
    else:
        data_zdm = data.copy()
        zero_dm_filter(data_zdm, good)
        print("[rfi] zero-DM filter applied (common-mode broadband RFI removed)")
    return Prepared(data=data, data_zdm=data_zdm, freqs=freqs, tsamp=tsamp, good=good, tscrunch=f)


# ----------------------------------------------------------------------------------------
# Periodicity search
# ----------------------------------------------------------------------------------------
def dm_grid(dm_lo: float, dm_hi: float, freqs: np.ndarray, tsamp: float, max_trials: int, tol: float = 1.0):
    sweep = K_DM * (freqs.min() ** -2 - freqs.max() ** -2)
    step = tol * tsamp / sweep
    n = int(math.ceil((dm_hi - dm_lo) / step)) + 1
    if n > max_trials:
        n = max_trials
    return np.linspace(dm_lo, dm_hi, n)


def normalised_power(series: np.ndarray, nfft: int) -> np.ndarray:
    """De-reddened power spectrum normalised to unit mean noise power."""
    x = series.astype(np.float64)
    x -= x.mean()
    p = np.abs(scipy.fft.rfft(x, n=nfft, workers=-1)) ** 2
    p[0] = 0.0
    n = p.size
    edges = [1]
    w = 8
    while edges[-1] < n:
        edges.append(min(n, edges[-1] + w))
        w = min(int(w * 1.4) + 1, 2048)
    edges = np.asarray(edges)
    centres = 0.5 * (edges[:-1] + edges[1:] - 1)
    meds = np.array([np.median(p[a:b]) for a, b in zip(edges[:-1], edges[1:])])
    meds = np.where(meds > 0, meds, np.max(meds) if meds.size and np.max(meds) > 0 else 1.0)
    baseline = np.interp(np.arange(n), centres, meds) / math.log(2.0)
    out = p / baseline
    out[0] = 0.0
    return out


def harmonic_sums(pn: np.ndarray, nharms=(1, 2, 4, 8, 16)) -> dict:
    """sig[nh][k]: sum of nh harmonics, fundamental at k/nh bins, as (S - nh)/sqrt(nh)."""
    n = pn.size
    out = {}
    k = np.arange(n, dtype=np.int64)
    for nh in nharms:
        s = np.zeros(n, dtype=np.float64)
        for h in range(1, nh + 1):
            idx = (k * h + nh // 2) // nh
            s += pn[np.minimum(idx, n - 1)]
        out[nh] = (s - nh) / math.sqrt(nh)
    return out


def top_peaks(sig: np.ndarray, lo: int, hi: int, k: int, excl: int) -> list[int]:
    lo = max(lo, 1)
    hi = min(hi, sig.size)
    if hi <= lo:
        return []
    seg = sig[lo:hi]
    m = min(seg.size, k * 64)
    idx = np.argpartition(seg, -m)[-m:]
    idx = idx[np.argsort(seg[idx])[::-1]]
    chosen: list[int] = []
    for i in idx:
        if all(abs(int(i) - j) > excl for j in chosen):
            chosen.append(int(i))
            if len(chosen) == k:
                break
    return [lo + i for i in chosen]


@dataclass
class Candidate:
    dm: float
    freq: float
    period: float
    sigma: float
    sigma_dm0: float
    score: float
    nharm: int


def periodicity_search(prep: Prepared, args):
    freqs, tsamp = prep.freqs, prep.tsamp
    max_delay = int(delay_samples(freqs, args.dm_max, tsamp).max())
    nout = prep.data_zdm.shape[1] - max_delay
    if nout < 4096:
        raise SystemExit(f"observation too short for dm_max={args.dm_max} (only {nout} samples left)")
    nfft = scipy.fft.next_fast_len(nout, real=True)
    df = 1.0 / (nfft * tsamp)
    nharms = tuple(h for h in (1, 2, 4, 8, 16) if h <= args.nharm)

    dms = dm_grid(0.0, args.dm_max, freqs, tsamp, args.max_dm_trials)
    print(f"[search] {dms.size} DM trials 0 .. {args.dm_max} (step {dms[1] - dms[0]:.4f}), "
          f"nfft={nfft:,}, df={df * 1e3:.4f} mHz, harmonics {nharms}, "
          f"{'numba' if HAVE_NUMBA else 'numpy'} kernel")

    # Undispersed reference: channel sum BEFORE zero-DM, flags terrestrial periodicities
    ref_series = prep.data[:, :nout].sum(axis=0)
    ref_sig = harmonic_sums(normalised_power(ref_series, nfft), nharms)

    cands: list[Candidate] = []
    fft_curve = np.zeros(dms.size)
    t0 = time.time()
    for j, dm in enumerate(dms):
        series = dedisperse(prep.data_zdm, delay_samples(freqs, dm, tsamp), nout)
        sig = harmonic_sums(normalised_power(series, nfft), nharms)
        for nh, s in sig.items():
            lo = int(math.ceil(args.fmin * nh / df))
            hi = int(args.fmax * nh / df)
            for kk in top_peaks(s, lo, hi, 3, 2 * nh):
                f = kk / nh * df
                s0 = float(ref_sig[nh][max(kk - 2 * nh, 0):kk + 2 * nh + 1].max())
                score = float(s[kk]) - max(0.0, s0)
                cands.append(Candidate(float(dm), f, 1.0 / f, float(s[kk]), s0, score, nh))
                fft_curve[j] = max(fft_curve[j], score)
        if (j + 1) % max(1, dms.size // 10) == 0 or j == dms.size - 1:
            el = time.time() - t0
            print(f"  ... {j + 1}/{dms.size} trials ({el:.1f} s, ETA {el / (j + 1) * (dms.size - j - 1):.0f} s)")

    eligible = [c for c in cands if c.dm >= args.dm_min]
    if not eligible:
        raise SystemExit("no candidates above dm_min")
    eligible.sort(key=lambda c: c.score, reverse=True)
    print("[search] top candidates (score = sigma - sigma at DM 0 before zero-DM):")
    for c in eligible[:8]:
        print(f"   DM {c.dm:8.3f}  P {c.period * 1e3:11.5f} ms  f {c.freq:10.5f} Hz  "
              f"sigma {c.sigma:7.2f}  dm0 {c.sigma_dm0:7.2f}  score {c.score:7.2f}  nh {c.nharm}")
    return eligible, dms, fft_curve, nout, nfft


def refine_period(series: np.ndarray, tsamp: float, period: float, nbins: int,
                  span: float = 2.0, nsteps: int = 81) -> tuple[float, float]:
    """Maximise folded-profile chi^2 over frequency f0 +/- span/T, then a finer pass."""
    T = series.size * tsamp
    var = float(np.var(series))
    best_f, best_c = 1.0 / period, -1.0
    for width, steps in ((span, nsteps), (4.0 * span / (nsteps - 1), 41)):
        fs = best_f + np.linspace(-width, width, steps) / T
        for f in fs:
            prof, cnt = fold(series, tsamp, 1.0 / f, nbins)
            c = profile_chi2(prof, cnt, var)
            if c > best_c:
                best_c, best_f = c, f
    return 1.0 / best_f, best_c


def resolve_harmonics(series: np.ndarray, tsamp: float, period: float) -> float:
    """If the search locked onto a sub-harmonic (k*P), folding at P/k doubles chi^2."""
    var = float(np.var(series))
    for k in (2, 3):
        nb = nbins_for(period / k, tsamp)
        base = profile_chi2(*fold(series, tsamp, period, nb), var) - (nb - 1)
        pk, ck = refine_period(series, tsamp, period / k, nb, span=1.0, nsteps=21)
        if ck - (nb - 1) > 1.5 * max(base, 1.0):
            print(f"[fold] sub-harmonic resolved: P/{k} folds {(ck - nb + 1) / max(base, 1):.2f}x stronger")
            return pk
    return period


# ----------------------------------------------------------------------------------------
# Fine DM curve via channel pre-folding
# ----------------------------------------------------------------------------------------
def prefold_channels(data: np.ndarray, tsamp: float, period: float, nfine: int) -> np.ndarray:
    n = data.shape[1]
    phase = np.mod(np.arange(n, dtype=np.float64) * (tsamp / period), 1.0)
    bins = np.minimum((phase * nfine).astype(np.int64), nfine - 1)
    cnt = np.bincount(bins, minlength=nfine).astype(np.float64)
    cnt[cnt == 0] = 1.0
    out = np.empty((data.shape[0], nfine), dtype=np.float64)
    for c in range(data.shape[0]):
        out[c] = np.bincount(bins, weights=data[c], minlength=nfine) / cnt
    return out


def align_prefold(pre: np.ndarray, freqs: np.ndarray, period: float, dm: float) -> np.ndarray:
    """Rotate each channel's fine profile by its dispersion delay (in phase)."""
    nfine = pre.shape[1]
    shift = np.round(delay_seconds(freqs, dm) / period * nfine).astype(np.int64) % nfine
    idx = (np.arange(nfine)[None, :] + shift[:, None]) % nfine
    return np.take_along_axis(pre, idx, axis=1)


def rebin(p: np.ndarray, nbins: int) -> np.ndarray:
    return p.reshape(*p.shape[:-1], nbins, p.shape[-1] // nbins).mean(axis=-1)


def dm_curve(pre, freqs, period, nbins, dms):
    return np.array([profile_snr(rebin(align_prefold(pre, freqs, period, dm).sum(axis=0), nbins))
                     for dm in dms])


# ----------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------
def subband(a: np.ndarray, nsub: int) -> np.ndarray:
    f = max(1, a.shape[0] // nsub)
    n = a.shape[0] // f * f
    return a[:n].reshape(n // f, f, *a.shape[1:]).mean(axis=1)


def make_plot(path: Path, prep: Prepared, hdr: FilHeader, res: dict, pre_best, pre_zero,
              dms_fine, curve, profile, pn_best, df) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.facecolor": "white"})
    freqs, tsamp = prep.freqs, prep.tsamp
    P, dm, nb = res["period_s"], res["dm"], res["nbins"]
    nsub = min(64, len(freqs))
    ext_f = (freqs.min(), freqs.max())

    fig = plt.figure(figsize=(15, 11))
    gs = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.28)

    # (a) raw dynamic spectrum
    ax = fig.add_subplot(gs[0, :2])
    sweep = float(delay_seconds(freqs, dm).max())
    win = float(np.clip(max(1.5 * sweep, 12 * P), 0.25, 8.0))
    nwin = min(prep.data.shape[1], int(win / tsamp))
    tdec = max(1, nwin // 1500)
    chunk = subband(prep.data[:, : nwin // tdec * tdec], nsub)
    chunk = chunk.reshape(chunk.shape[0], -1, tdec).mean(axis=2)
    vlo, vhi = np.percentile(chunk, [2, 99.5])
    ax.imshow(chunk, aspect="auto", origin="upper", cmap="inferno", vmin=vlo, vmax=vhi,
              extent=(0, chunk.shape[1] * tdec * tsamp, ext_f[0], ext_f[1]), interpolation="nearest")
    peak_phase = (np.argmax(profile) + 0.5) / nb
    fline = np.linspace(freqs.min(), freqs.max(), 200)
    for k in range(int(win / P) + 1):
        t_hi = (k + peak_phase) * P
        if t_hi > win:
            break
        if k >= 6:
            break
        ax.plot(t_hi + K_DM * dm * (fline ** -2.0 - freqs.max() ** -2.0), fline,
                "--", color="cyan", lw=0.8, alpha=0.8)
    ax.set_xlim(0, chunk.shape[1] * tdec * tsamp)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (MHz)")
    ax.set_title(f"(a) Dynamic spectrum, first {win:.2f} s (cleaned, before zero-DM); "
                 f"dashed = predicted DM {dm:.2f} sweep")

    # (b) summary text
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    lines = [
        ("Source", hdr.source_name),
        ("Telescope", f"{hdr.telescope} / {hdr.machine}"),
        ("MJD", f"{hdr.tstart:.6f}"),
        ("Band", f"{freqs.min():.1f}-{freqs.max():.1f} MHz, {len(freqs)} ch"),
        ("t_samp", f"{tsamp * 1e6:.2f} us  (x{prep.tscrunch})"),
        ("Duration", f"{prep.data.shape[1] * tsamp:.2f} s"),
        ("", ""),
        ("Best DM", f"{dm:.3f} pc cm^-3"),
        ("DM FWHM", f"{res['dm_fwhm']:.3f}"),
        ("Period", f"{P * 1e3:.6f} ms"),
        ("Frequency", f"{1 / P:.5f} Hz"),
        ("Fold S/N", f"{res['snr']:.1f}  ({nb} bins)"),
        ("S/N at DM 0", f"{res['snr_dm0']:.1f}"),
        ("FFT sigma", f"{res['fft_sigma']:.1f} ({res['fft_nharm']} harm.)"),
        ("Zero-DM", "on" if res["zero_dm"] else "off"),
        ("Flagged ch", f"{int((~prep.good).sum())}"),
        ("Kernel", "Numba" if HAVE_NUMBA else "NumPy"),
    ]
    y = 0.98
    ax.text(0.0, y, "Detection summary", fontsize=12, weight="bold", va="top", transform=ax.transAxes)
    y -= 0.09
    for k_, v in lines:
        ax.text(0.0, y, k_, va="top", transform=ax.transAxes, family="monospace")
        ax.text(0.38, y, v, va="top", transform=ax.transAxes, family="monospace")
        y -= 0.052

    # (c)/(d) folded phase-frequency at DM 0 and best DM, 2 rotations
    for col, (pre, title) in enumerate(((pre_zero, "(c) Folded at DM = 0: dispersion sweep"),
                                         (pre_best, f"(d) Folded at DM = {dm:.2f}: aligned"))):
        ax = fig.add_subplot(gs[1, col])
        img = subband(rebin(pre, nb), nsub)
        img = img - np.median(img, axis=1, keepdims=True)
        img = np.hstack([img, img])
        lo, hi = np.percentile(img, [1, 99.7])
        ax.imshow(img, aspect="auto", origin="upper", cmap="inferno", vmin=lo, vmax=hi,
                  extent=(0, 2, ext_f[0], ext_f[1]), interpolation="nearest")
        ax.set_xlabel("Pulse phase")
        ax.set_ylabel("Frequency (MHz)")
        ax.set_title(title)

    # (e) DM curve
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(dms_fine, curve, color="#1f77b4", lw=1.2)
    ax.axvline(dm, color="crimson", ls="--", lw=1)
    ax.set_xlabel("DM (pc cm$^{-3}$)")
    ax.set_ylabel("Folded S/N")
    ax.set_title("(e) DM search curve")
    ax.grid(alpha=0.3)

    # (f) power spectrum
    ax = fig.add_subplot(gs[2, 0])
    fr = np.arange(pn_best.size) * df
    fmax_plot = min(fr[-1], 12.5 / P)
    m = (fr > 0.2) & (fr <= fmax_plot)
    ax.plot(fr[m], pn_best[m], color="0.25", lw=0.5)
    for h in range(1, 13):
        if h / P <= fmax_plot:
            ax.axvline(h / P, color="crimson", alpha=0.35, lw=0.8, ls=":")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalised power")
    ax.set_title(f"(f) Power spectrum at DM {dm:.2f} (dotted: harmonics of 1/P)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)

    # (g) 2-phase profile
    ax = fig.add_subplot(gs[2, 1:])
    ph = (np.arange(2 * nb) + 0.5) / nb
    prof2 = np.concatenate([profile, profile])
    med = np.median(profile)
    sig = 1.4826 * np.median(np.abs(profile - med)) or profile.std() or 1.0
    ax.step(ph, (prof2 - med) / sig, where="mid", color="k", lw=1.1)
    ax.fill_between(ph, 0, (prof2 - med) / sig, step="mid", alpha=0.15, color="#1f77b4")
    ax.set_xlim(0, 2)
    ax.set_xlabel("Pulse phase (2 rotations)")
    ax.set_ylabel("Amplitude (sigma)")
    ax.set_title(f"(g) Folded pulse profile: P = {P * 1e3:.5f} ms, DM = {dm:.3f}, S/N = {res['snr']:.1f}")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Pulsar detection: {hdr.source_name}  ({hdr.path.name})", fontsize=14, weight="bold")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def export_web(outdir: Path, prep: Prepared, hdr: FilHeader, res: dict, dms_fine, curve, args) -> None:
    P, dm = res["period_s"], res["dm"]
    tsamp0 = prep.tsamp
    dec = max(1, int(round(P / (args.web_nbins * tsamp0))))
    tsamp_w = tsamp0 * dec

    nchan0 = prep.data.shape[0]
    fch = int(math.ceil(nchan0 / args.web_max_chans))
    nchan_w = nchan0 // fch
    data = prep.data[: nchan_w * fch]
    freqs_w = prep.freqs[: nchan_w * fch].reshape(nchan_w, fch).mean(axis=1)
    good_w = prep.good[: nchan_w * fch].reshape(nchan_w, fch).any(axis=1)

    nds = data.shape[1] // dec
    sweep = K_DM * (freqs_w.min() ** -2 - freqs_w.max() ** -2)
    dm_max_w = float(math.ceil((max(1.6 * dm + 20.0, dm + 30.0)) / 10.0) * 10.0)
    # keep at least half of the slice usable after the largest delay
    max_total = int(min(nds, args.web_max_values // nchan_w))
    dm_cap = 0.5 * max_total * tsamp_w / sweep
    if dm_max_w > dm_cap:
        dm_max_w = float(math.floor(dm_cap))
    nsamp_w = max_total

    block = data[:, : nsamp_w * dec]
    if dec > 1:
        block = block.reshape(nchan_w * fch, nsamp_w, dec).mean(axis=2)
    if fch > 1:
        block = block.reshape(nchan_w, fch, nsamp_w).sum(axis=1) / math.sqrt(fch)
    # re-normalise so every good channel has unit robust scale in the downsampled slice
    block = block.astype(np.float64)
    med = np.median(block, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(block - med), axis=1, keepdims=True)
    sd = block.std(axis=1, keepdims=True)
    scale = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
    block = ((block - med) / scale).astype(np.float32)
    block[~good_w] = 0.0
    block = np.ascontiguousarray(block)

    # Python reference S/N on exactly this slice (zero-DM on) for cross-checking the web kernels
    zd = block.copy()
    zero_dm_filter(zd, good_w)
    maxd = int(delay_samples(freqs_w, dm_max_w, tsamp_w).max())
    nout = nsamp_w - maxd
    nb = nbins_for(P, tsamp_w)
    s_best = dedisperse(zd, delay_samples(freqs_w, dm, tsamp_w), nout)
    snr_slice = profile_snr(fold(s_best, tsamp_w, P, nb)[0])
    s_zero = dedisperse(zd, delay_samples(freqs_w, 0.0, tsamp_w), nout)
    snr_slice0 = profile_snr(fold(s_zero, tsamp_w, P, nb)[0])

    binpath = outdir / "web_slice.bin"
    block.astype("<f4").tofile(binpath)

    keep = np.unique(np.linspace(0, len(dms_fine) - 1, min(400, len(dms_fine))).astype(int))
    meta = {
        "format": "float32-le",
        "layout": "channel-major [nchan][nsamp]",
        "nchan": int(nchan_w),
        "nsamp": int(nsamp_w),
        "tsamp_s": float(tsamp_w),
        "freqs_mhz": [round(float(f), 6) for f in freqs_w],
        "good_channels": [bool(g) for g in good_w],
        "fref_mhz": float(freqs_w.max()),
        "period_s": float(P),
        "dm_best": float(dm),
        "dm_max": float(dm_max_w),
        "nbins": int(nb),
        "time_decimation": int(dec * prep.tscrunch),
        "chan_decimation": int(fch),
        "zero_dm_applied": False,
        "snr_python_slice": round(float(snr_slice), 3),
        "snr_python_slice_dm0": round(float(snr_slice0), 3),
        "snr_python_full": round(float(res["snr"]), 3),
        "source_name": hdr.source_name,
        "telescope": hdr.telescope,
        "machine": hdr.machine,
        "mjd_start": float(hdr.tstart),
        "observation_file": hdr.path.name,
        "dm_curve_python": {
            "dm": [round(float(dms_fine[i]), 4) for i in keep],
            "snr": [round(float(curve[i]), 3) for i in keep],
        },
        "k_dm": K_DM,
    }
    with open(outdir / "web_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[web] {binpath.name}: {nchan_w} ch x {nsamp_w:,} samples, tsamp {tsamp_w * 1e6:.1f} us "
          f"(x{dec}), {binpath.stat().st_size / 1e6:.1f} MB; web DM range 0..{dm_max_w:.0f}")
    print(f"[web] reference S/N on slice: {snr_slice:.2f} at DM {dm:.3f}, {snr_slice0:.2f} at DM 0 "
          f"({nb} bins)")


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def _portable_path(p: Path) -> str:
    """Repo-relative POSIX path when possible, so results files carry no local user paths."""
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def fwhm(x: np.ndarray, y: np.ndarray) -> float:
    i = int(np.argmax(y))
    half = 0.5 * (y[i] + np.median(y))
    lo = i
    while lo > 0 and y[lo] > half:
        lo -= 1
    hi = i
    while hi < y.size - 1 and y[hi] > half:
        hi += 1
    return float(x[hi] - x[lo])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filterbank", type=Path)
    ap.add_argument("--outdir", type=Path, default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--dm-min", type=float, default=2.0, help="ignore candidates below this DM (RFI)")
    ap.add_argument("--dm-max", type=float, default=200.0)
    ap.add_argument("--max-dm-trials", type=int, default=600)
    ap.add_argument("--fmin", type=float, default=0.5, help="lowest spin frequency searched (Hz)")
    ap.add_argument("--fmax", type=float, default=1000.0, help="highest spin frequency searched (Hz)")
    ap.add_argument("--nharm", type=int, default=16, choices=(1, 2, 4, 8, 16))
    ap.add_argument("--clip", type=float, default=6.0, help="clip normalised samples at +/- this sigma")
    ap.add_argument("--chan-sigma", type=float, default=6.0, help="channel-flagging threshold")
    ap.add_argument("--no-zero-dm", action="store_true", help="disable the zero-DM filter")
    ap.add_argument("--tscrunch", type=int, default=1, help="average N time samples on read")
    ap.add_argument("--max-seconds", type=float, default=None, help="only read the first N seconds")
    ap.add_argument("--period", type=float, default=None, help="known period (s): skip FFT search")
    ap.add_argument("--dm", type=float, default=None, help="known DM: skip the DM selection")
    ap.add_argument("--nbins", type=int, default=None, help="profile bins (default: auto)")
    ap.add_argument("--web-nbins", type=int, default=64, help="target phase bins for the web slice")
    ap.add_argument("--web-max-chans", type=int, default=128)
    ap.add_argument("--web-max-values", type=int, default=4_000_000, help="cap on nchan*nsamp in slice")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-web", action="store_true")
    args = ap.parse_args(argv)

    if not args.filterbank.exists():
        print(f"error: {args.filterbank} not found; run src/python/fetch_data.py first", file=sys.stderr)
        return 1
    args.outdir.mkdir(parents=True, exist_ok=True)
    T0 = time.time()

    hdr = read_header(args.filterbank)
    print(f"[info] {hdr.source_name} | {hdr.telescope}/{hdr.machine} | {hdr.nchans} ch, "
          f"{hdr.nbits}-bit, tsamp {hdr.tsamp * 1e6:.2f} us, {hdr.duration:.2f} s")
    if HAVE_NUMBA:
        print("[info] Numba available: JIT-compiling kernels (first run caches them)")
    else:
        print("[info] Numba not available: using vectorised NumPy kernels")

    prep = prepare(hdr, args)
    freqs, tsamp = prep.freqs, prep.tsamp

    # --- 1. blind periodicity search (or user-provided ephemeris) ----------------------
    fft_sigma, fft_nharm = float("nan"), 0
    cands_out: list[dict] = []
    max_delay = int(delay_samples(freqs, args.dm_max, tsamp).max())
    nout = prep.data_zdm.shape[1] - max_delay
    if nout < 4096:
        print(f"error: observation too short for dm_max={args.dm_max}", file=sys.stderr)
        return 1
    nfft = scipy.fft.next_fast_len(nout, real=True)
    if args.period is None:
        cands, _, _, nout, nfft = periodicity_search(prep, args)
        best = cands[0]
        if args.dm is not None:
            near = [c for c in cands if abs(c.dm - args.dm) <= max(1.0, 0.05 * args.dm)]
            best = near[0] if near else best
        dm_c, P_c = (args.dm if args.dm is not None else best.dm), best.period
        fft_sigma, fft_nharm = best.sigma, best.nharm
        cands_out = [asdict(c) for c in cands[:20]]
    else:
        dm_c = args.dm if args.dm is not None else 0.5 * args.dm_max
        P_c = args.period
        print(f"[search] skipped: using supplied period {P_c * 1e3:.6f} ms")

    # --- 2. refine period at the candidate DM -------------------------------------------
    series = dedisperse(prep.data_zdm, delay_samples(freqs, dm_c, tsamp), nout)
    nb = args.nbins or nbins_for(P_c, tsamp)
    P, _ = refine_period(series, tsamp, P_c, nb)
    if args.period is None:
        P = resolve_harmonics(series, tsamp, P)
    nb = args.nbins or nbins_for(P, tsamp)
    print(f"[fold] refined period {P * 1e3:.6f} ms (search {P_c * 1e3:.6f} ms), {nb} bins")

    # --- 3. fine DM curve from pre-folded channels --------------------------------------
    nfine = nb * FINE_BINS_PER_BIN
    pre = prefold_channels(prep.data_zdm, tsamp, P, nfine)
    dms_fine = dm_grid(0.0, args.dm_max, freqs, tsamp, 2000, tol=0.5)
    curve = dm_curve(pre, freqs, P, nb, dms_fine)
    if args.dm is not None:
        dm = float(args.dm)
    else:
        m = dms_fine >= args.dm_min
        dm = float(dms_fine[m][np.argmax(curve[m])])
    print(f"[dm] fine DM curve ({dms_fine.size} trials): peak S/N {curve.max():.2f} at DM {dm:.3f}")

    # --- 4. final refine + fold at the best DM ------------------------------------------
    series = dedisperse(prep.data_zdm, delay_samples(freqs, dm, tsamp), nout)
    P, _ = refine_period(series, tsamp, P, nb, span=0.5, nsteps=41)
    profile, _ = fold(series, tsamp, P, nb)
    snr = profile_snr(profile)
    series0 = dedisperse(prep.data_zdm, delay_samples(freqs, 0.0, tsamp), nout)
    snr0 = profile_snr(fold(series0, tsamp, P, nb)[0])
    pre = prefold_channels(prep.data_zdm, tsamp, P, nfine)
    pre_best = align_prefold(pre, freqs, P, dm)
    pre_zero = pre
    dm_w = fwhm(dms_fine, curve)

    print("=" * 72)
    print(f" DETECTION  {hdr.source_name}")
    print(f"   DM     = {dm:.3f} pc cm^-3   (DM-curve FWHM {dm_w:.3f})")
    print(f"   Period = {P * 1e3:.6f} ms   (f = {1 / P:.6f} Hz)")
    print(f"   S/N    = {snr:.2f} folded at best DM   vs   {snr0:.2f} at DM 0")
    print("=" * 72)

    res = {
        "source_name": hdr.source_name,
        "file": str(hdr.path.name),
        "dm": dm,
        "dm_fwhm": dm_w,
        "period_s": P,
        "freq_hz": 1.0 / P,
        "snr": snr,
        "snr_dm0": snr0,
        "nbins": nb,
        "fft_sigma": fft_sigma,
        "fft_nharm": fft_nharm,
        "zero_dm": not args.no_zero_dm,
        "tsamp_s": tsamp,
        "nchan": int(len(freqs)),
        "flagged_channels": np.where(~prep.good)[0].tolist(),
        "numba": HAVE_NUMBA,
        "candidates": cands_out,
        "args": {k: (_portable_path(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }

    if not args.no_plot:
        pn = normalised_power(series, nfft)
        df = 1.0 / (nfft * tsamp)
        png = args.outdir / "detection_summary.png"
        make_plot(png, prep, hdr, res, pre_best, pre_zero, dms_fine, curve, profile, pn, df)
        print(f"[plot] {png}")

    if not args.no_web:
        export_web(args.outdir, prep, hdr, res, dms_fine, curve, args)

    res["runtime_s"] = time.time() - T0
    with open(args.outdir / "pipeline_results.json", "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(f"[done] results -> {args.outdir / 'pipeline_results.json'}  ({res['runtime_s']:.1f} s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

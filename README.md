# Real-Data Pulsar De-Dispersion & Interactive WebAssembly Visualizer

A computational-astrophysics project that takes a **real radio-telescope observation**
(a Green Bank Telescope L-band SIGPROC filterbank) and recovers the pulsar inside it with
the classic single-pulse/periodicity pipeline:

1. **Incoherent de-dispersion** over a grid of trial dispersion measures (DM)
2. **Zero-DM RFI mitigation** (subtracting the broadband, undispersed common mode)
3. **FFT periodicity search** with incoherent harmonic summing
4. **Epoch folding** at the detected period, with a fine DM search on the folded S/N

The Python pipeline is the reference solver. It writes publication-style detection plots
and exports a downsampled slice of the data for a browser dashboard. There, a C++17 kernel
compiled to **WebAssembly** (with a pure-JavaScript fallback) re-de-disperses the slice
live as you drag a DM slider, redrawing the waterfall, the folded profile and the DM curve
at 60 FPS.

---

## Physics

### Dispersion
Free electrons along the line of sight slow down low radio frequencies more than high
ones. A pulse emitted at one instant arrives at frequency *f* delayed relative to a
reference frequency *f*<sub>ref</sub> by

$$
\Delta t(f) = k_\mathrm{DM}\;\mathrm{DM}\;\left(f^{-2} - f_\mathrm{ref}^{-2}\right),
\qquad k_\mathrm{DM} = 4.148808\times10^{3}\ \mathrm{s\,MHz^{2}\,pc^{-1}\,cm^{3}}
$$

where DM = ∫ *n*<sub>e</sub> d*l* (pc cm<sup>-3</sup>). In a dynamic spectrum (frequency
vs. time) each pulse therefore traces a quadratic sweep.

### Incoherent de-dispersion
For a trial DM every channel *c* is shifted earlier by its delay in samples
*d*<sub>c</sub> = round(Δ*t*(*f*<sub>c</sub>)/*t*<sub>samp</sub>) and the channels are
summed:

$$ s_\mathrm{DM}[i] = \sum_c x_c[i + d_c] $$

At the correct DM the sweep straightens and the pulse adds coherently across the band, so
S/N grows roughly as √N<sub>chan</sub>. The pipeline uses a DM grid whose spacing keeps the
residual smear across the band near one sample, then refines with a fine grid.

### Zero-DM RFI filter
Terrestrial interference is undispersed: it hits every channel at the same instant.
Subtracting the mean over channels at each time sample,
*x*<sub>c</sub>[*i*] ← *x*<sub>c</sub>[*i*] − ⟨*x*[*i*]⟩<sub>c</sub>, removes it
(Eatough, Keane & Lyne 2009). A dispersed pulsar signal is spread over many samples in
the sum, so it survives almost intact.

### Periodicity search and folding
The de-dispersed series is Fourier transformed; the power spectrum is de-reddened and
normalised, and harmonics are summed (1, 2, 4, 8, 16) because narrow pulses spread power
over many harmonics. The candidate with the highest summed power that is *not* present at
DM = 0 (to reject RFI) is refined by folding,

$$ \phi_i = \left(\frac{t_i}{P}\right) \bmod 1, \qquad p[b] = \langle s[i]\rangle_{\lfloor \phi_i N_\mathrm{bins}\rfloor = b} $$

and maximising the profile χ² over a small period grid. The folded profile S/N is
the best boxcar S/N: `max_w Σ_w(p − median) / (σ_MAD √w)`.
The same definition is used in Python, C++ and JavaScript, so their numbers agree.

---

## Data

`fetch_data.py` downloads `GBT_Lband_PSR.fil` (~25 MB), the real GBT L-band pulsar
observation that Scott Ransom distributes with the
[PRESTO search tutorial](https://www.cv.nrao.edu/~sransom/PRESTO_search_tutorial.pdf).
The pipeline does **not** hard-code the pulsar's DM or period: it finds them blind.

Raw `.fil` files go in `data/raw/` and are git-ignored.

---

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Numba is optional at runtime: if it fails to import, the pipeline falls back to vectorised
NumPy (slower, same results).

## Run the Python pipeline

```powershell
python src/python/fetch_data.py
python src/python/inspect_fil.py data/raw/GBT_Lband_PSR.fil
python src/python/pipeline.py data/raw/GBT_Lband_PSR.fil
```

Outputs in `data/processed/`:

| File | Contents |
|---|---|
| `detection_summary.png` | 6-panel detection plot: raw dynamic spectrum, folded sweep at DM 0, folded and aligned at the best DM, DM curve, harmonic-summed power spectrum, 2-phase profile |
| `pipeline_results.json` | Best DM, period, S/N, candidate list, run parameters |
| `web_slice.bin` | Float32 little-endian, channel-major `[nchan][nsamp]` normalised slice |
| `web_meta.json` | Shape, sampling time, channel frequencies, reference DM/period, Python DM curve |

Useful options: `--dm-max`, `--dm-min`, `--no-zero-dm`, `--period <s>` / `--dm <DM>` to skip
the blind search, `--tscrunch N`, `--max-seconds`. Run `python src/python/pipeline.py -h`.

## Build the WebAssembly kernel

Requires the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html).
From WSL2 or Git Bash with `emsdk_env` sourced:

```bash
bash src/cpp/build_wasm.sh
```

This writes `web/wasm/dedisperse.js` and `web/wasm/dedisperse.wasm`. Without them the
dashboard runs on the JavaScript fallback kernel; the badge in the header shows which
backend is active.

## Run the dashboard

Serve the **repository root** (the page fetches `../data/processed/web_slice.bin`):

```powershell
python -m http.server 8000
```

Then open <http://localhost:8000/web/>.

Controls:
- **DM slider / number box**: re-de-disperses the slice every frame
- **Auto-lock**: glides to the peak of the DM curve computed in the browser
- **Zero-DM RFI filter**: toggles the common-mode subtraction (the DM curve is recomputed)
- **Waterfall view**: *Folded* (frequency vs pulse phase, where the dispersion sweep is
  obvious even for weak pulsars) or *Time* (raw dynamic spectrum window)
- **Click the DM curve** to jump to that DM

### Zero-leak design
`dd_init` allocates every buffer the kernel will ever need (raw data, filtered copy,
series, waterfall image, folded waterfall, profile, DM curve, fine prefold, bin table,
delays) once on the WASM heap. Every per-frame call writes into those buffers, and
JavaScript reads them through typed-array views that are created once and refreshed only if
the heap is ever resized. Dragging the slider performs no allocation in C++ or JS.

---

## Repository layout

```text
├── data/raw/            raw .fil (git-ignored)
├── data/processed/      web slice, metadata, PNGs
├── src/python/          fetch_data.py, inspect_fil.py, pipeline.py
├── src/cpp/             dedisperse.cpp, build_wasm.sh
└── web/                 index.html, style.css, app.js, wasm/
```

## References
- Lorimer & Kramer, *Handbook of Pulsar Astronomy* (2005), ch. 4–6
- Eatough, Keane & Lyne (2009), MNRAS 395, 410: the zero-DM filter
- Ransom (2001), PhD thesis, and PRESTO: harmonic summing and folding

Author: Anirudh Bingi

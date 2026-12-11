# CLAUDE.md — Pulsar De-Dispersion & Interactive WebAssembly Visualizer

## Project Identity & Goal
- **Project:** Real-Data Pulsar De-Dispersion & Interactive WebAssembly Visualizer
- **Purpose:** Computational astrophysics portfolio project demonstrating real radio telescope signal processing (incoherent de-dispersion, zero-DM RFI mitigation, and epoch folding) paired with a 60 FPS interactive WebAssembly + HTML5 Canvas DM scrubber.
- **Author:** Anirudh Bingi

## Development Environment
- **OS:** Windows (PowerShell / WSL2) with Antigravity IDE + Claude Code
- **Hardware:** AMD Ryzen 9 7950X, NVIDIA RTX 3060 12GB, 32GB DDR5
- **Languages & Toolchains:**
  - Python 3 (`numpy`, `scipy`, `matplotlib`, `numba`, `your`)
  - C++17 compiled to WebAssembly via Emscripten (`emcc`)
  - Vanilla HTML5 / CSS3 / ES6+ JavaScript + HTML5 Canvas (no heavy frontend frameworks)

## Repository Layout
```text
pulsar-dedispersion/
├── CLAUDE.md                 # Persistent project context (this file)
├── README.md                 # Setup, build, and scientific documentation
├── requirements.txt          # Python dependencies
├── data/
│   ├── raw/                  # Raw .fil telescope binaries (gitignored; do not commit)
│   └── processed/            # Downsampled web_slice.bin, web_meta.json, verification PNGs
├── src/
│   ├── cpp/
│   │   ├── dedisperse.cpp    # C++ incoherent de-dispersion, RFI filter & folding kernel
│   │   └── build_wasm.sh     # Emscripten build script -> outputs to web/wasm/
│   └── python/
│       ├── fetch_data.py     # Downloads real GBT L-band .fil observation
│       ├── inspect_fil.py    # Reads and prints SIGPROC filterbank header metadata
│       └── pipeline.py       # Python reference solver, DM search, and web slice exporter
└── web/
    ├── wasm/                 # Compiled dedisperse.js and dedisperse.wasm
    ├── index.html            # Dark-mode astrophysics visualizer UI
    ├── style.css             # Responsive scientific dashboard layout
    └── app.js                # Loads web_slice.bin, calls WASM (with JS fallback), draws Canvas

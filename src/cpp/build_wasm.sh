#!/usr/bin/env bash
# Build the de-dispersion kernel to WebAssembly.
#
# Prerequisite: Emscripten SDK activated in this shell, e.g.
#   source ~/emsdk/emsdk_env.sh
# Usage (from anywhere):
#   bash src/cpp/build_wasm.sh            # optimised build
#   bash src/cpp/build_wasm.sh --debug    # assertions + debug info
# Output: web/wasm/dedisperse.js + web/wasm/dedisperse.wasm
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SRC="${SCRIPT_DIR}/dedisperse.cpp"
OUT_DIR="${ROOT}/web/wasm"

EMXX="$(command -v em++ || true)"
if [[ -z "${EMXX}" ]]; then
    echo "error: em++ not found. Install and activate the Emscripten SDK:" >&2
    echo "  git clone https://github.com/emscripten-core/emsdk.git ~/emsdk" >&2
    echo "  cd ~/emsdk && ./emsdk install latest && ./emsdk activate latest" >&2
    echo "  source ~/emsdk/emsdk_env.sh" >&2
    exit 1
fi

OPT_FLAGS=(-O3 -flto)
if [[ "${1:-}" == "--debug" ]]; then
    OPT_FLAGS=(-O1 -g -sASSERTIONS=2 -sSAFE_HEAP=1)
fi

EXPORTS='["_dd_init","_dd_free","_dd_raw_ptr","_dd_freq_ptr","_dd_good_ptr","_dd_series_ptr","_dd_wf_ptr","_dd_foldwf_ptr","_dd_profile_ptr","_dd_curve_ptr","_dd_nout","_dd_configure","_dd_set_zero_dm","_dd_dedisperse","_dd_waterfall","_dd_fold","_dd_dm_curve","_dd_version","_malloc","_free"]'

mkdir -p "${OUT_DIR}"
echo "[build] $(em++ --version | head -n 1)"
echo "[build] ${SRC} -> ${OUT_DIR}/dedisperse.{js,wasm}"

em++ "${SRC}" \
    -std=c++17 \
    "${OPT_FLAGS[@]}" \
    -sWASM=1 \
    -sMODULARIZE=1 \
    -sEXPORT_NAME=createDedisperseModule \
    -sENVIRONMENT=web,worker \
    -sFILESYSTEM=0 \
    -sALLOW_MEMORY_GROWTH=1 \
    -sINITIAL_MEMORY=64MB \
    -sMAXIMUM_MEMORY=1GB \
    -sEXPORTED_FUNCTIONS="${EXPORTS}" \
    -sEXPORTED_RUNTIME_METHODS='["HEAPF32","HEAPF64","HEAPU8"]' \
    -o "${OUT_DIR}/dedisperse.js"

ls -lh "${OUT_DIR}/dedisperse.js" "${OUT_DIR}/dedisperse.wasm"
echo "[build] done. Serve the repo root and open http://localhost:8000/web/"

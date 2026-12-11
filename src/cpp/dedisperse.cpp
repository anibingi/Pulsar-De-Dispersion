// dedisperse.cpp - incoherent de-dispersion, zero-DM RFI filter and epoch-folding kernel.
//
// Compiled to WebAssembly with Emscripten (see build_wasm.sh). Also compiles natively
// (g++ -std=c++17 -O2 -DDD_NATIVE_TEST dedisperse.cpp) for a quick self-test.
//
// Memory model: dd_init() allocates every buffer the kernel will ever use, once. All other
// entry points only write into those buffers, so scrubbing the DM slider in the browser
// performs zero heap allocations (no growth, no leaks). JavaScript writes the data slice
// into dd_raw_ptr()/dd_freq_ptr()/dd_good_ptr() and reads results via the other pointers.
//
// Data layout: channel-major float32 [nchan][nsamp], channel 0 = highest frequency.
// Every numerical definition (delays, folding, prefold DM curve, boxcar S/N) matches
// src/python/pipeline.py and the JS fallback in web/app.js.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define DD_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define DD_EXPORT extern "C"
#endif

namespace {

constexpr double K_DM = 4.148808e3;  // s MHz^2 pc^-1 cm^3
constexpr int SNR_WIDTHS[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
constexpr int FINE_PER_BIN = 16;

struct Kernel {
    // dimensions / capacities
    int nchan = 0, nsamp = 0, maxbins = 0, maxtrials = 0, maxcols = 0, maxfine = 0;
    // configuration
    double tsamp = 0.0, period = 1.0, dm_max = 0.0, fref = 0.0;
    int nout = 0;
    int zero_dm = 0;
    // input buffers (written by JS)
    float* raw = nullptr;        // nchan * nsamp
    double* freq = nullptr;      // nchan (MHz)
    uint8_t* good = nullptr;     // nchan
    // working / output buffers
    float* work = nullptr;       // nchan * nsamp (raw or zero-DM filtered)
    float* series = nullptr;     // nsamp
    float* wf = nullptr;         // nchan * maxcols time waterfall image
    float* foldwf = nullptr;     // nchan * maxbins folded waterfall
    float* profile = nullptr;    // maxbins
    float* curve = nullptr;      // maxtrials
    double* prefold = nullptr;   // nchan * maxfine
    double* fineprof = nullptr;  // maxfine
    double* tmpprof = nullptr;   // maxbins
    double* scratch = nullptr;   // maxfine (median sorting)
    double* delay_s = nullptr;   // nchan, delay in seconds for current DM
    int* delays = nullptr;       // nchan, delay in samples
    int32_t* binidx = nullptr;   // nsamp
    int32_t* bincnt = nullptr;   // maxbins
    int32_t* finecnt = nullptr;  // maxfine
    // caches
    int bin_nbins = -1;
    double bin_period = -1.0;
    int prefold_nfine = -1;
    bool prefold_valid = false;
};

Kernel K;

template <typename T>
void release(T*& p) {
    std::free(p);
    p = nullptr;
}

template <typename T>
bool alloc(T*& p, size_t n) {
    p = static_cast<T*>(std::calloc(n > 0 ? n : 1, sizeof(T)));
    return p != nullptr;
}

void free_all() {
    release(K.raw); release(K.freq); release(K.good); release(K.work); release(K.series);
    release(K.wf); release(K.foldwf); release(K.profile); release(K.curve); release(K.prefold);
    release(K.fineprof); release(K.tmpprof); release(K.scratch); release(K.delay_s);
    release(K.delays); release(K.binidx); release(K.bincnt); release(K.finecnt);
    K.nchan = K.nsamp = K.maxbins = K.maxtrials = K.maxcols = K.maxfine = 0;
    K.nout = 0;
    K.bin_nbins = -1;
    K.prefold_valid = false;
}

void build_work() {
    const size_t n = static_cast<size_t>(K.nchan) * K.nsamp;
    std::memcpy(K.work, K.raw, n * sizeof(float));
    if (K.zero_dm) {
        int ngood = 0;
        float* acc = K.series;  // reuse as temporary accumulator
        std::fill(acc, acc + K.nsamp, 0.0f);
        for (int c = 0; c < K.nchan; ++c) {
            if (!K.good[c]) continue;
            ++ngood;
            const float* row = K.work + static_cast<size_t>(c) * K.nsamp;
            for (int i = 0; i < K.nsamp; ++i) acc[i] += row[i];
        }
        if (ngood > 0) {
            const float inv = 1.0f / static_cast<float>(ngood);
            for (int i = 0; i < K.nsamp; ++i) acc[i] *= inv;
            for (int c = 0; c < K.nchan; ++c) {
                if (!K.good[c]) continue;
                float* row = K.work + static_cast<size_t>(c) * K.nsamp;
                for (int i = 0; i < K.nsamp; ++i) row[i] -= acc[i];
            }
        }
    }
    K.prefold_valid = false;
}

void compute_delays(double dm) {
    const double inv_ref2 = 1.0 / (K.fref * K.fref);
    const int dmax = K.nsamp - K.nout;
    for (int c = 0; c < K.nchan; ++c) {
        const double f = K.freq[c];
        const double ds = K_DM * dm * (1.0 / (f * f) - inv_ref2);
        K.delay_s[c] = ds;
        long d = std::lround(ds / K.tsamp);
        if (d < 0) d = 0;
        if (d > dmax) d = dmax;
        K.delays[c] = static_cast<int>(d);
    }
}

void ensure_bins(int nbins) {
    if (nbins == K.bin_nbins && K.period == K.bin_period) return;
    const double step = K.tsamp / K.period;
    std::fill(K.bincnt, K.bincnt + nbins, 0);
    for (int i = 0; i < K.nout; ++i) {
        double ph = std::fmod(static_cast<double>(i) * step, 1.0);
        int b = static_cast<int>(ph * nbins);
        if (b >= nbins) b = nbins - 1;
        if (b < 0) b = 0;
        K.binidx[i] = b;
        K.bincnt[b] += 1;
    }
    K.bin_nbins = nbins;
    K.bin_period = K.period;
}

double median_of(double* v, int n) {
    std::sort(v, v + n);
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Best circular boxcar S/N with median / MAD noise; matches pipeline.profile_snr.
double snr_of(const double* p, int n) {
    if (n <= 0) return 0.0;
    for (int i = 0; i < n; ++i) K.scratch[i] = p[i];
    const double med = median_of(K.scratch, n);
    for (int i = 0; i < n; ++i) K.scratch[i] = std::fabs(p[i] - med);
    double sig = 1.4826 * median_of(K.scratch, n);
    if (!(sig > 0.0)) {
        double m = 0.0, v = 0.0;
        for (int i = 0; i < n; ++i) m += p[i];
        m /= n;
        for (int i = 0; i < n; ++i) v += (p[i] - m) * (p[i] - m);
        sig = std::sqrt(v / n);
    }
    if (!(sig > 0.0)) return 0.0;
    const int wmax = std::max(1, n / 4);
    double best = 0.0;
    for (int w : SNR_WIDTHS) {
        if (w > wmax) break;
        double s = 0.0;
        for (int k = 0; k < w; ++k) s += p[k % n] - med;
        double smax = s;
        for (int start = 1; start < n; ++start) {
            s += (p[(start + w - 1) % n] - med) - (p[start - 1] - med);
            if (s > smax) smax = s;
        }
        const double v = smax / (sig * std::sqrt(static_cast<double>(w)));
        if (v > best) best = v;
    }
    return best;
}

void ensure_prefold(int nfine) {
    if (K.prefold_valid && K.prefold_nfine == nfine) return;
    const double step = K.tsamp / K.period;
    std::fill(K.finecnt, K.finecnt + nfine, 0);
    // bin index per sample (reuse binidx; invalidates the coarse bin cache)
    for (int i = 0; i < K.nsamp; ++i) {
        double ph = std::fmod(static_cast<double>(i) * step, 1.0);
        int b = static_cast<int>(ph * nfine);
        if (b >= nfine) b = nfine - 1;
        K.binidx[i] = b;
        K.finecnt[b] += 1;
    }
    K.bin_nbins = -1;
    for (int c = 0; c < K.nchan; ++c) {
        double* row = K.prefold + static_cast<size_t>(c) * nfine;
        std::fill(row, row + nfine, 0.0);
        if (!K.good[c]) continue;
        const float* x = K.work + static_cast<size_t>(c) * K.nsamp;
        for (int i = 0; i < K.nsamp; ++i) row[K.binidx[i]] += x[i];
        for (int b = 0; b < nfine; ++b) row[b] /= (K.finecnt[b] > 0 ? K.finecnt[b] : 1);
    }
    K.prefold_nfine = nfine;
    K.prefold_valid = true;
}

}  // namespace

// ----------------------------------------------------------------------------------------
// Public API
// ----------------------------------------------------------------------------------------
DD_EXPORT int dd_init(int nchan, int nsamp, int maxbins, int maxtrials, int maxcols) {
    free_all();
    if (nchan <= 0 || nsamp <= 0 || maxbins <= 0 || maxtrials <= 0 || maxcols <= 0) return 0;
    K.nchan = nchan;
    K.nsamp = nsamp;
    K.maxbins = maxbins;
    K.maxtrials = maxtrials;
    K.maxcols = maxcols;
    K.maxfine = maxbins * FINE_PER_BIN;
    const size_t nc = static_cast<size_t>(nchan);
    const size_t ns = static_cast<size_t>(nsamp);
    bool ok = alloc(K.raw, nc * ns) && alloc(K.work, nc * ns) && alloc(K.freq, nc) &&
              alloc(K.good, nc) && alloc(K.series, ns) && alloc(K.wf, nc * maxcols) &&
              alloc(K.foldwf, nc * maxbins) && alloc(K.profile, static_cast<size_t>(maxbins)) &&
              alloc(K.curve, static_cast<size_t>(maxtrials)) &&
              alloc(K.prefold, nc * K.maxfine) && alloc(K.fineprof, static_cast<size_t>(K.maxfine)) &&
              alloc(K.tmpprof, static_cast<size_t>(maxbins)) &&
              alloc(K.scratch, static_cast<size_t>(K.maxfine)) && alloc(K.delay_s, nc) &&
              alloc(K.delays, nc) && alloc(K.binidx, ns) && alloc(K.bincnt, static_cast<size_t>(maxbins)) &&
              alloc(K.finecnt, static_cast<size_t>(K.maxfine));
    if (!ok) {
        free_all();
        return 0;
    }
    for (int c = 0; c < nchan; ++c) K.good[c] = 1;
    return 1;
}

DD_EXPORT void dd_free() { free_all(); }

DD_EXPORT float* dd_raw_ptr() { return K.raw; }
DD_EXPORT double* dd_freq_ptr() { return K.freq; }
DD_EXPORT uint8_t* dd_good_ptr() { return K.good; }
DD_EXPORT float* dd_series_ptr() { return K.series; }
DD_EXPORT float* dd_wf_ptr() { return K.wf; }
DD_EXPORT float* dd_foldwf_ptr() { return K.foldwf; }
DD_EXPORT float* dd_profile_ptr() { return K.profile; }
DD_EXPORT float* dd_curve_ptr() { return K.curve; }
DD_EXPORT int dd_nout() { return K.nout; }

// Call after the raw data, frequencies and good-channel flags have been written.
// Returns the number of de-dispersed output samples valid at every DM <= dm_max.
DD_EXPORT int dd_configure(double tsamp, double period, double dm_max) {
    if (K.nchan == 0 || tsamp <= 0.0 || period <= 0.0) return 0;
    K.tsamp = tsamp;
    K.period = period;
    K.dm_max = dm_max;
    K.fref = K.freq[0];
    for (int c = 1; c < K.nchan; ++c) K.fref = std::max(K.fref, K.freq[c]);
    const double fmin = *std::min_element(K.freq, K.freq + K.nchan);
    const double maxd = K_DM * dm_max * (1.0 / (fmin * fmin) - 1.0 / (K.fref * K.fref)) / tsamp;
    const int dmax = static_cast<int>(std::lround(maxd));
    K.nout = std::max(0, K.nsamp - dmax);
    K.bin_nbins = -1;
    build_work();
    return K.nout;
}

DD_EXPORT void dd_set_zero_dm(int on) {
    K.zero_dm = on ? 1 : 0;
    if (K.nout > 0) build_work();
}

// series[i] = sum_c work[c][i + d_c],  i < nout.
DD_EXPORT int dd_dedisperse(double dm) {
    if (K.nout <= 0) return 0;
    compute_delays(dm);
    std::fill(K.series, K.series + K.nout, 0.0f);
    for (int c = 0; c < K.nchan; ++c) {
        if (!K.good[c]) continue;
        const float* x = K.work + static_cast<size_t>(c) * K.nsamp + K.delays[c];
        for (int i = 0; i < K.nout; ++i) K.series[i] += x[i];
    }
    return K.nout;
}

// De-dispersed time-domain waterfall: wf[c][j] = mean_k work[c][start + j*decim + k + d_c].
DD_EXPORT int dd_waterfall(double dm, int start, int ncols, int decim) {
    if (K.nout <= 0) return 0;
    ncols = std::min(ncols, K.maxcols);
    decim = std::max(1, decim);
    start = std::max(0, start);
    compute_delays(dm);
    const float inv = 1.0f / static_cast<float>(decim);
    for (int c = 0; c < K.nchan; ++c) {
        float* out = K.wf + static_cast<size_t>(c) * ncols;
        const float* x = K.work + static_cast<size_t>(c) * K.nsamp + K.delays[c];
        for (int j = 0; j < ncols; ++j) {
            const int i0 = start + j * decim;
            if (i0 + decim > K.nout) {
                out[j] = 0.0f;
                continue;
            }
            float s = 0.0f;
            for (int k = 0; k < decim; ++k) s += x[i0 + k];
            out[j] = s * inv;
        }
    }
    return ncols;
}

// Fold every channel at the current DM: foldwf[c][b] (per-bin mean) and profile[b]
// (sum over channels). Returns the boxcar S/N of the profile.
DD_EXPORT double dd_fold(double dm, int nbins) {
    if (K.nout <= 0) return 0.0;
    nbins = std::max(2, std::min(nbins, K.maxbins));
    ensure_bins(nbins);
    compute_delays(dm);
    std::fill(K.tmpprof, K.tmpprof + nbins, 0.0);
    for (int c = 0; c < K.nchan; ++c) {
        float* row = K.foldwf + static_cast<size_t>(c) * nbins;
        std::fill(row, row + nbins, 0.0f);
        if (!K.good[c]) continue;
        const float* x = K.work + static_cast<size_t>(c) * K.nsamp + K.delays[c];
        for (int i = 0; i < K.nout; ++i) row[K.binidx[i]] += x[i];
        for (int b = 0; b < nbins; ++b) {
            row[b] /= static_cast<float>(K.bincnt[b] > 0 ? K.bincnt[b] : 1);
            K.tmpprof[b] += row[b];
        }
    }
    for (int b = 0; b < nbins; ++b) K.profile[b] = static_cast<float>(K.tmpprof[b]);
    return snr_of(K.tmpprof, nbins);
}

// Folded S/N vs DM for ntrials DMs evenly spaced over [dm_lo, dm_hi], using per-channel
// pre-folded fine profiles rotated by each channel's dispersion delay in phase.
// Writes curve[0..ntrials) and returns the index of the maximum.
DD_EXPORT int dd_dm_curve(double dm_lo, double dm_hi, int ntrials, int nbins) {
    if (K.nout <= 0) return -1;
    ntrials = std::max(1, std::min(ntrials, K.maxtrials));
    nbins = std::max(2, std::min(nbins, K.maxbins));
    const int nfine = nbins * FINE_PER_BIN;
    ensure_prefold(nfine);
    const double inv_ref2 = 1.0 / (K.fref * K.fref);
    int best = 0;
    for (int t = 0; t < ntrials; ++t) {
        const double dm = ntrials > 1 ? dm_lo + (dm_hi - dm_lo) * t / (ntrials - 1) : dm_lo;
        std::fill(K.fineprof, K.fineprof + nfine, 0.0);
        for (int c = 0; c < K.nchan; ++c) {
            if (!K.good[c]) continue;
            const double f = K.freq[c];
            const double ds = K_DM * dm * (1.0 / (f * f) - inv_ref2);
            long s = std::lround(ds / K.period * nfine) % nfine;
            if (s < 0) s += nfine;
            const double* row = K.prefold + static_cast<size_t>(c) * nfine;
            const int sh = static_cast<int>(s);
            const int tail = nfine - sh;
            for (int b = 0; b < tail; ++b) K.fineprof[b] += row[b + sh];
            for (int b = tail; b < nfine; ++b) K.fineprof[b] += row[b - tail];
        }
        for (int b = 0; b < nbins; ++b) {
            double s = 0.0;
            for (int k = 0; k < FINE_PER_BIN; ++k) s += K.fineprof[b * FINE_PER_BIN + k];
            K.tmpprof[b] = s / FINE_PER_BIN;
        }
        K.curve[t] = static_cast<float>(snr_of(K.tmpprof, nbins));
        if (K.curve[t] > K.curve[best]) best = t;
    }
    return best;
}

DD_EXPORT int dd_version() { return 100; }

#ifdef DD_NATIVE_TEST
// Native self-test: inject a dispersed periodic pulse and check the kernel finds its DM.
#include <cstdio>
#include <random>
int main() {
    const int nchan = 64, nsamp = 40000;
    const double tsamp = 256e-6, period = 0.0714, dm_true = 50.0;
    if (!dd_init(nchan, nsamp, 128, 400, 1024)) return 1;
    double* f = dd_freq_ptr();
    for (int c = 0; c < nchan; ++c) f[c] = 1500.0 - c * (400.0 / nchan);
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.f, 1.f);
    float* raw = dd_raw_ptr();
    for (int c = 0; c < nchan; ++c) {
        const double d = K_DM * dm_true * (1.0 / (f[c] * f[c]) - 1.0 / (f[0] * f[0]));
        for (int i = 0; i < nsamp; ++i) {
            double ph = std::fmod(i * tsamp - d, period) / period;
            if (ph < 0) ph += 1.0;
            raw[static_cast<size_t>(c) * nsamp + i] = g(rng) + (std::fabs(ph - 0.3) < 0.02 ? 1.0f : 0.0f);
        }
    }
    std::printf("nout = %d\n", dd_configure(tsamp, period, 120.0));
    dd_set_zero_dm(1);
    const int best = dd_dm_curve(0.0, 120.0, 241, 64);
    std::printf("best trial DM = %.2f (curve S/N %.2f)\n", 120.0 * best / 240.0, dd_curve_ptr()[best]);
    std::printf("fold S/N at DM 50 = %.2f, at DM 0 = %.2f\n", dd_fold(50.0, 64), dd_fold(0.0, 64));
    dd_free();
    return 0;
}
#endif

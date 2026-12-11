/* Pulsar De-Dispersion Visualizer
 *
 * Loads the real-data slice exported by src/python/pipeline.py, hands it to the C++/WASM
 * kernel (or an equivalent pure-JS kernel if the WASM build is absent), and redraws three
 * synchronized canvases whenever the DM changes:
 *   - dynamic spectrum waterfall (folded: frequency vs phase, or time: frequency vs time)
 *   - 2-rotation folded pulse profile
 *   - DM search curve (folded S/N vs DM, computed in the browser)
 *
 * Kernel buffers are allocated once at init; per-frame work only writes into them.
 * Append ?backend=js to the URL to force the JavaScript kernel for comparison.
 */
'use strict';

(() => {
  // ------------------------------------------------------------------------------------
  // Constants (shared definitions with pipeline.py and dedisperse.cpp)
  // ------------------------------------------------------------------------------------
  const K_DM = 4.148808e3;                       // s MHz^2 pc^-1 cm^3
  const SNR_WIDTHS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
  const FINE_PER_BIN = 16;
  const MAX_BINS = 128;
  const MAX_TRIALS = 600;
  const MAX_COLS = 1024;
  const CURVE_TRIALS = 400;
  const META_URL = '../data/processed/web_meta.json';
  const DATA_URL = '../data/processed/web_slice.bin';
  const WASM_JS_URL = 'wasm/dedisperse.js';

  // ------------------------------------------------------------------------------------
  // Shared numerics
  // ------------------------------------------------------------------------------------
  /** In-place insertion sort of a[0..n) (n is small: <= 2048). */
  function sortPrefix(a, n) {
    for (let i = 1; i < n; i++) {
      const x = a[i];
      let j = i - 1;
      while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
      a[j + 1] = x;
    }
  }

  function medianPrefix(a, n) {
    sortPrefix(a, n);
    return (n % 2) ? a[(n - 1) >> 1] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
  }

  /** Robust centre and scale (median, 1.4826*MAD, falling back to std). */
  function robustStats(p, n, scratch, out) {
    for (let i = 0; i < n; i++) scratch[i] = p[i];
    const med = medianPrefix(scratch, n);
    for (let i = 0; i < n; i++) scratch[i] = Math.abs(p[i] - med);
    let sig = 1.4826 * medianPrefix(scratch, n);
    if (!(sig > 0)) {
      let m = 0, v = 0;
      for (let i = 0; i < n; i++) m += p[i];
      m /= n;
      for (let i = 0; i < n; i++) v += (p[i] - m) * (p[i] - m);
      sig = Math.sqrt(v / n);
    }
    out.med = med;
    out.sig = sig;
    return out;
  }

  /** Best circular boxcar S/N; identical to profile_snr() in pipeline.py and snr_of() in C++. */
  const _rs = { med: 0, sig: 0 };
  function snrOf(p, n, scratch) {
    if (n <= 0) return 0;
    robustStats(p, n, scratch, _rs);
    const med = _rs.med, sig = _rs.sig;
    if (!(sig > 0)) return 0;
    const wmax = Math.max(1, Math.floor(n / 4));
    let best = 0;
    for (const w of SNR_WIDTHS) {
      if (w > wmax) break;
      let s = 0;
      for (let k = 0; k < w; k++) s += p[k % n] - med;
      let smax = s;
      for (let start = 1; start < n; start++) {
        s += (p[(start + w - 1) % n] - med) - (p[start - 1] - med);
        if (s > smax) smax = s;
      }
      const v = smax / (sig * Math.sqrt(w));
      if (v > best) best = v;
    }
    return best;
  }

  // ------------------------------------------------------------------------------------
  // Pure-JavaScript kernel: line-for-line mirror of src/cpp/dedisperse.cpp
  // ------------------------------------------------------------------------------------
  class JsKernel {
    constructor() { this.backend = 'js'; }

    init(nchan, nsamp, maxbins, maxtrials, maxcols) {
      this.nchan = nchan; this.nsamp = nsamp; this.maxbins = maxbins;
      this.maxtrials = maxtrials; this.maxcols = maxcols; this.maxfine = maxbins * FINE_PER_BIN;
      const nc = nchan, ns = nsamp;
      this.raw = new Float32Array(nc * ns);
      this.work = new Float32Array(nc * ns);
      this.freq = new Float64Array(nc);
      this.good = new Uint8Array(nc).fill(1);
      this.series = new Float32Array(ns);
      this.wf = new Float32Array(nc * maxcols);
      this.foldwf = new Float32Array(nc * maxbins);
      this.profile = new Float32Array(maxbins);
      this.curve = new Float32Array(maxtrials);
      this.prefold = new Float64Array(nc * this.maxfine);
      this.fineprof = new Float64Array(this.maxfine);
      this.tmpprof = new Float64Array(maxbins);
      this.scratch = new Float64Array(this.maxfine);
      this.delayS = new Float64Array(nc);
      this.delays = new Int32Array(nc);
      this.binidx = new Int32Array(ns);
      this.bincnt = new Int32Array(maxbins);
      this.finecnt = new Int32Array(this.maxfine);
      this.binNbins = -1; this.binPeriod = -1;
      this.prefoldN = -1; this.prefoldValid = false;
      this.zeroDM = 0; this.nout = 0;
      this.tsamp = 0; this.period = 1; this.fref = 0;
      return true;
    }

    views() { return this; }

    configure(tsamp, period, dmMax) {
      this.tsamp = tsamp; this.period = period;
      let fref = -Infinity, fmin = Infinity;
      for (let c = 0; c < this.nchan; c++) {
        fref = Math.max(fref, this.freq[c]);
        fmin = Math.min(fmin, this.freq[c]);
      }
      this.fref = fref;
      const maxd = K_DM * dmMax * (1 / (fmin * fmin) - 1 / (fref * fref)) / tsamp;
      this.nout = Math.max(0, this.nsamp - Math.round(maxd));
      this.binNbins = -1;
      this._buildWork();
      return this.nout;
    }

    setZeroDM(on) {
      this.zeroDM = on ? 1 : 0;
      if (this.nout > 0) this._buildWork();
    }

    _buildWork() {
      const { nchan, nsamp, work, raw, good } = this;
      work.set(raw);
      if (this.zeroDM) {
        const acc = this.series;
        acc.fill(0);
        let ngood = 0;
        for (let c = 0; c < nchan; c++) {
          if (!good[c]) continue;
          ngood++;
          const o = c * nsamp;
          for (let i = 0; i < nsamp; i++) acc[i] += work[o + i];
        }
        if (ngood > 0) {
          const inv = 1 / ngood;
          for (let i = 0; i < nsamp; i++) acc[i] *= inv;
          for (let c = 0; c < nchan; c++) {
            if (!good[c]) continue;
            const o = c * nsamp;
            for (let i = 0; i < nsamp; i++) work[o + i] -= acc[i];
          }
        }
      }
      this.prefoldValid = false;
    }

    _computeDelays(dm) {
      const invRef2 = 1 / (this.fref * this.fref);
      const dmax = this.nsamp - this.nout;
      for (let c = 0; c < this.nchan; c++) {
        const f = this.freq[c];
        const ds = K_DM * dm * (1 / (f * f) - invRef2);
        this.delayS[c] = ds;
        let d = Math.round(ds / this.tsamp);
        if (d < 0) d = 0;
        if (d > dmax) d = dmax;
        this.delays[c] = d;
      }
    }

    _ensureBins(nbins) {
      if (nbins === this.binNbins && this.period === this.binPeriod) return;
      const step = this.tsamp / this.period;
      const { binidx, bincnt } = this;
      bincnt.fill(0, 0, nbins);
      for (let i = 0; i < this.nout; i++) {
        let b = Math.floor(((i * step) % 1) * nbins);
        if (b >= nbins) b = nbins - 1;
        if (b < 0) b = 0;
        binidx[i] = b;
        bincnt[b]++;
      }
      this.binNbins = nbins;
      this.binPeriod = this.period;
    }

    _ensurePrefold(nfine) {
      if (this.prefoldValid && this.prefoldN === nfine) return;
      const step = this.tsamp / this.period;
      const { binidx, finecnt, prefold, work, nsamp, nchan, good } = this;
      finecnt.fill(0, 0, nfine);
      for (let i = 0; i < nsamp; i++) {
        let b = Math.floor(((i * step) % 1) * nfine);
        if (b >= nfine) b = nfine - 1;
        binidx[i] = b;
        finecnt[b]++;
      }
      this.binNbins = -1;
      for (let c = 0; c < nchan; c++) {
        const o = c * nfine;
        prefold.fill(0, o, o + nfine);
        if (!good[c]) continue;
        const xo = c * nsamp;
        for (let i = 0; i < nsamp; i++) prefold[o + binidx[i]] += work[xo + i];
        for (let b = 0; b < nfine; b++) prefold[o + b] /= (finecnt[b] > 0 ? finecnt[b] : 1);
      }
      this.prefoldN = nfine;
      this.prefoldValid = true;
    }

    dedisperse(dm) {
      if (this.nout <= 0) return 0;
      this._computeDelays(dm);
      const { series, work, nsamp, nout, delays, good } = this;
      series.fill(0, 0, nout);
      for (let c = 0; c < this.nchan; c++) {
        if (!good[c]) continue;
        const o = c * nsamp + delays[c];
        for (let i = 0; i < nout; i++) series[i] += work[o + i];
      }
      return nout;
    }

    waterfall(dm, start, ncols, decim) {
      if (this.nout <= 0) return 0;
      ncols = Math.min(ncols, this.maxcols);
      decim = Math.max(1, decim);
      start = Math.max(0, start);
      this._computeDelays(dm);
      const { wf, work, nsamp, nout, delays } = this;
      const inv = 1 / decim;
      for (let c = 0; c < this.nchan; c++) {
        const oo = c * ncols;
        const xo = c * nsamp + delays[c];
        for (let j = 0; j < ncols; j++) {
          const i0 = start + j * decim;
          if (i0 + decim > nout) { wf[oo + j] = 0; continue; }
          let s = 0;
          for (let k = 0; k < decim; k++) s += work[xo + i0 + k];
          wf[oo + j] = s * inv;
        }
      }
      return ncols;
    }

    fold(dm, nbins) {
      if (this.nout <= 0) return 0;
      nbins = Math.max(2, Math.min(nbins, this.maxbins));
      this._ensureBins(nbins);
      this._computeDelays(dm);
      const { foldwf, work, nsamp, nout, delays, binidx, bincnt, tmpprof, profile, good } = this;
      tmpprof.fill(0, 0, nbins);
      for (let c = 0; c < this.nchan; c++) {
        const ro = c * nbins;
        foldwf.fill(0, ro, ro + nbins);
        if (!good[c]) continue;
        const xo = c * nsamp + delays[c];
        for (let i = 0; i < nout; i++) foldwf[ro + binidx[i]] += work[xo + i];
        for (let b = 0; b < nbins; b++) {
          foldwf[ro + b] /= (bincnt[b] > 0 ? bincnt[b] : 1);
          tmpprof[b] += foldwf[ro + b];
        }
      }
      for (let b = 0; b < nbins; b++) profile[b] = tmpprof[b];
      return snrOf(tmpprof, nbins, this.scratch);
    }

    dmCurve(dmLo, dmHi, ntrials, nbins) {
      if (this.nout <= 0) return -1;
      ntrials = Math.max(1, Math.min(ntrials, this.maxtrials));
      nbins = Math.max(2, Math.min(nbins, this.maxbins));
      const nfine = nbins * FINE_PER_BIN;
      this._ensurePrefold(nfine);
      const invRef2 = 1 / (this.fref * this.fref);
      const { fineprof, prefold, tmpprof, curve, freq, good, nchan, period } = this;
      let best = 0;
      for (let t = 0; t < ntrials; t++) {
        const dm = ntrials > 1 ? dmLo + (dmHi - dmLo) * t / (ntrials - 1) : dmLo;
        fineprof.fill(0, 0, nfine);
        for (let c = 0; c < nchan; c++) {
          if (!good[c]) continue;
          const f = freq[c];
          const ds = K_DM * dm * (1 / (f * f) - invRef2);
          let sh = Math.round(ds / period * nfine) % nfine;
          if (sh < 0) sh += nfine;
          const o = c * nfine;
          const tail = nfine - sh;
          for (let b = 0; b < tail; b++) fineprof[b] += prefold[o + b + sh];
          for (let b = tail; b < nfine; b++) fineprof[b] += prefold[o + b - tail];
        }
        for (let b = 0; b < nbins; b++) {
          let s = 0;
          const o = b * FINE_PER_BIN;
          for (let k = 0; k < FINE_PER_BIN; k++) s += fineprof[o + k];
          tmpprof[b] = s / FINE_PER_BIN;
        }
        curve[t] = snrOf(tmpprof, nbins, this.scratch);
        if (curve[t] > curve[best]) best = t;
      }
      return best;
    }
  }

  // ------------------------------------------------------------------------------------
  // WebAssembly kernel wrapper (same interface as JsKernel)
  // ------------------------------------------------------------------------------------
  class WasmKernel {
    constructor(mod) {
      this.backend = 'wasm';
      this.m = mod;
      this._buf = null;
      this._views = null;
    }

    init(nchan, nsamp, maxbins, maxtrials, maxcols) {
      const ok = this.m._dd_init(nchan, nsamp, maxbins, maxtrials, maxcols);
      if (!ok) return false;
      Object.assign(this, { nchan, nsamp, maxbins, maxtrials, maxcols });
      const m = this.m;
      // pointers are fixed for the lifetime of the module after dd_init
      this.ptr = {
        raw: m._dd_raw_ptr(), freq: m._dd_freq_ptr(), good: m._dd_good_ptr(),
        series: m._dd_series_ptr(), wf: m._dd_wf_ptr(), foldwf: m._dd_foldwf_ptr(),
        profile: m._dd_profile_ptr(), curve: m._dd_curve_ptr(),
      };
      this._buf = null;
      return true;
    }

    /** Typed-array views onto the WASM heap; rebuilt only if the heap was resized. */
    views() {
      const heapF32 = this.m.HEAPF32;
      if (heapF32.buffer === this._buf && this._views) return this._views;
      const buf = heapF32.buffer;
      const { nchan, nsamp, maxbins, maxtrials, maxcols, ptr } = this;
      this._views = {
        raw: new Float32Array(buf, ptr.raw, nchan * nsamp),
        freq: new Float64Array(buf, ptr.freq, nchan),
        good: new Uint8Array(buf, ptr.good, nchan),
        series: new Float32Array(buf, ptr.series, nsamp),
        wf: new Float32Array(buf, ptr.wf, nchan * maxcols),
        foldwf: new Float32Array(buf, ptr.foldwf, nchan * maxbins),
        profile: new Float32Array(buf, ptr.profile, maxbins),
        curve: new Float32Array(buf, ptr.curve, maxtrials),
      };
      this._buf = buf;
      return this._views;
    }

    configure(tsamp, period, dmMax) { return this.m._dd_configure(tsamp, period, dmMax); }
    setZeroDM(on) { this.m._dd_set_zero_dm(on ? 1 : 0); }
    dedisperse(dm) { return this.m._dd_dedisperse(dm); }
    waterfall(dm, start, ncols, decim) { return this.m._dd_waterfall(dm, start, ncols, decim); }
    fold(dm, nbins) { return this.m._dd_fold(dm, nbins); }
    dmCurve(lo, hi, n, nbins) { return this.m._dd_dm_curve(lo, hi, n, nbins); }
    get nout() { return this.m._dd_nout(); }
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function createKernel() {
    const forceJs = new URLSearchParams(location.search).get('backend') === 'js';
    if (!forceJs) {
      try {
        await loadScript(WASM_JS_URL);
        if (typeof window.createDedisperseModule !== 'function') throw new Error('factory missing');
        const mod = await window.createDedisperseModule({ locateFile: (p) => `wasm/${p}` });
        if (!mod.HEAPF32) throw new Error('HEAPF32 not exported by this build');
        return new WasmKernel(mod);
      } catch (err) {
        console.warn(`[kernel] WebAssembly unavailable (${err.message}); using JavaScript fallback`);
      }
    }
    return new JsKernel();
  }

  // ------------------------------------------------------------------------------------
  // DOM
  // ------------------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const ui = {
    obsInfo: $('obs-info'), backend: $('backend-badge'), fps: $('fps-badge'),
    slider: $('dm-slider'), input: $('dm-input'), lock: $('lock-btn'), zero: $('zero-btn'),
    zdm: $('zdm-toggle'), viewFold: $('view-fold'), viewTime: $('view-time'),
    windowSel: $('window-select'), windowWrap: $('window-wrap'), binsSel: $('bins-select'),
    snr: $('stat-snr'), peak: $('stat-peak'), pydm: $('stat-pydm'), period: $('stat-period'),
    sweep: $('stat-sweep'), kernel: $('stat-kernel'),
    wfCanvas: $('wf-canvas'), profCanvas: $('prof-canvas'), dmCanvas: $('dm-canvas'),
    wfTitle: $('wf-title'), wfHint: $('wf-hint'),
    overlay: $('overlay'), overlayMsg: $('overlay-msg'),
  };

  function showError(msg) {
    ui.overlay.classList.remove('hidden');
    ui.overlay.classList.add('error');
    ui.overlayMsg.textContent = msg;
  }
  function setStatus(msg) { ui.overlayMsg.textContent = msg; }

  // ------------------------------------------------------------------------------------
  // Colour map (inferno-like, 256 entries)
  // ------------------------------------------------------------------------------------
  const LUT = (() => {
    const stops = [
      [0.00, 0, 0, 4], [0.14, 40, 11, 84], [0.29, 101, 21, 110], [0.43, 159, 42, 99],
      [0.57, 212, 72, 66], [0.71, 245, 125, 21], [0.86, 250, 193, 39], [1.00, 252, 255, 164],
    ];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let k = 0;
      while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const a = stops[k], b = stops[k + 1];
      const u = (t - a[0]) / (b[0] - a[0]);
      for (let j = 0; j < 3; j++) lut[i * 3 + j] = a[j + 1] + (b[j + 1] - a[j + 1]) * u;
    }
    return lut;
  })();

  // ------------------------------------------------------------------------------------
  // Canvas helpers
  // ------------------------------------------------------------------------------------
  const COLORS = {
    axis: '#55627d', grid: 'rgba(120,140,180,0.10)', text: '#8f9bb3',
    accent: '#ffb347', accent2: '#5ec8ff', good: '#57e3a0', py: 'rgba(200,210,230,0.45)',
  };

  function prepCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function niceTicks(lo, hi, target) {
    const span = hi - lo;
    if (!(span > 0)) return [lo];
    const raw = span / Math.max(1, target);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * span; v += step) out.push(v);
    return out;
  }

  function fmtTick(v, step) {
    const d = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step) + 1e-9));
    return v.toFixed(d);
  }

  /** Axes box with ticks. x/y ranges in data units; y may be inverted (yTopIsMax=false). */
  function drawAxes(ctx, box, xr, yr, xlabel, ylabel, opts = {}) {
    const { l, t, w, h } = box;
    ctx.save();
    ctx.font = '11px Inter, Segoe UI, sans-serif';
    ctx.fillStyle = COLORS.text;
    ctx.strokeStyle = COLORS.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(l + 0.5, t + 0.5, w - 1, h - 1);

    const xt = niceTicks(xr[0], xr[1], Math.max(2, Math.floor(w / 80)));
    const xstep = xt.length > 1 ? xt[1] - xt[0] : 1;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const v of xt) {
      const x = l + (v - xr[0]) / (xr[1] - xr[0]) * w;
      if (opts.grid) { ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(x, t); ctx.lineTo(x, t + h); ctx.stroke(); }
      ctx.strokeStyle = COLORS.axis;
      ctx.beginPath(); ctx.moveTo(x, t + h); ctx.lineTo(x, t + h + 4); ctx.stroke();
      ctx.fillText(fmtTick(v, xstep), x, t + h + 6);
    }
    const yt = niceTicks(Math.min(yr[0], yr[1]), Math.max(yr[0], yr[1]), Math.max(2, Math.floor(h / 45)));
    const ystep = yt.length > 1 ? yt[1] - yt[0] : 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const v of yt) {
      const y = t + h - (v - yr[0]) / (yr[1] - yr[0]) * h;
      if (opts.grid) { ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(l + w, y); ctx.stroke(); }
      ctx.strokeStyle = COLORS.axis;
      ctx.beginPath(); ctx.moveTo(l - 4, y); ctx.lineTo(l, y); ctx.stroke();
      ctx.fillText(fmtTick(v, ystep), l - 6, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xlabel, l + w / 2, t + h + 32);
    ctx.save();
    ctx.translate(l - (opts.yLabelOffset || 44), t + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'top';
    ctx.fillText(ylabel, 0, 0);
    ctx.restore();
    ctx.restore();
  }

  // ------------------------------------------------------------------------------------
  // Application state
  // ------------------------------------------------------------------------------------
  const S = {
    kernel: null, meta: null, nout: 0,
    dm: 0, zeroDM: true, view: 'fold', windowPeriods: 16, nbins: 64,
    dirty: true, glide: null,
    snr: 0, curveBest: 0, curveTrials: CURVE_TRIALS, curveMax: 0,
    curve: new Float32Array(MAX_TRIALS),
    timeCols: 0, timeDecim: 1,
    kernelMs: 0, fpsFrames: 0, fpsT0: 0,
    fmin: 0, fmax: 0,
    dmPlotBox: null,
  };
  const scratch = new Float64Array(MAX_BINS * FINE_PER_BIN);
  const statsTmp = { med: 0, sig: 0 };
  let rowMean = null;          // Float64Array(nchan), allocated once
  let wfOff = null, wfOffCtx = null, wfImg = null;

  // ------------------------------------------------------------------------------------
  // Compute
  // ------------------------------------------------------------------------------------
  function recomputeCurve() {
    const t0 = performance.now();
    const k = S.kernel;
    S.curveBest = k.dmCurve(0, S.meta.dm_max, S.curveTrials, S.nbins);
    const c = k.views().curve;
    S.curveMax = 0;
    for (let i = 0; i < S.curveTrials; i++) { S.curve[i] = c[i]; S.curveMax = Math.max(S.curveMax, c[i]); }
    const peakDm = curveDm(S.curveBest);
    ui.peak.textContent = `${peakDm.toFixed(2)}  (S/N ${S.curve[S.curveBest].toFixed(1)})`;
    console.info(`[kernel] DM curve: ${S.curveTrials} trials in ${(performance.now() - t0).toFixed(1)} ms, ` +
      `peak DM ${peakDm.toFixed(3)}`);
    S.dirty = true;
  }

  function curveDm(i) { return S.meta.dm_max * i / (S.curveTrials - 1); }

  function updateTimeWindow() {
    const P = S.meta.period_s, ts = S.meta.tsamp_s;
    const wantSamp = S.windowPeriods > 0 ? Math.round(S.windowPeriods * P / ts) : S.nout;
    const wsamp = Math.max(8, Math.min(S.nout, wantSamp));
    S.timeDecim = Math.max(1, Math.ceil(wsamp / MAX_COLS));
    S.timeCols = Math.max(1, Math.floor(wsamp / S.timeDecim));
  }

  function computeFrame() {
    const k = S.kernel;
    const t0 = performance.now();
    S.snr = k.fold(S.dm, S.nbins);
    if (S.view === 'time') k.waterfall(S.dm, 0, S.timeCols, S.timeDecim);
    const dt = performance.now() - t0;
    S.kernelMs = S.kernelMs ? 0.85 * S.kernelMs + 0.15 * dt : dt;
  }

  // ------------------------------------------------------------------------------------
  // Renderers
  // ------------------------------------------------------------------------------------
  function drawWaterfall() {
    const { ctx, w, h } = prepCanvas(ui.wfCanvas);
    const v = S.kernel.views();
    const nchan = S.meta.nchan;
    const good = v.good;
    const fold = S.view === 'fold';
    const nb = S.nbins;
    const cols = fold ? 2 * nb : S.timeCols;
    const stride = fold ? nb : S.timeCols;
    const src = fold ? v.foldwf : v.wf;
    const ncolsData = fold ? nb : S.timeCols;

    // per-channel mean removal, then a global robust-ish scale
    let sum2 = 0, cnt = 0;
    for (let c = 0; c < nchan; c++) {
      if (!good[c]) { rowMean[c] = 0; continue; }
      let s = 0;
      const o = c * stride;
      for (let j = 0; j < ncolsData; j++) s += src[o + j];
      const m = s / ncolsData;
      rowMean[c] = m;
      for (let j = 0; j < ncolsData; j++) { const d = src[o + j] - m; sum2 += d * d; }
      cnt += ncolsData;
    }
    const sd = cnt > 0 ? Math.sqrt(sum2 / cnt) || 1 : 1;
    const lo = -2.0 * sd, hi = (fold ? 4.5 : 3.5) * sd;
    const scale = 255 / (hi - lo);

    const px = wfImg.data;
    const W = MAX_COLS;
    for (let c = 0; c < nchan; c++) {
      const o = c * stride;
      const m = rowMean[c];
      let p = c * W * 4;
      if (!good[c]) {
        for (let j = 0; j < cols; j++, p += 4) { px[p] = 22; px[p + 1] = 26; px[p + 2] = 36; px[p + 3] = 255; }
        continue;
      }
      for (let j = 0; j < cols; j++, p += 4) {
        const x = src[o + (fold ? j % nb : j)] - m;
        let q = ((x - lo) * scale) | 0;
        if (q < 0) q = 0; else if (q > 255) q = 255;
        const l3 = q * 3;
        px[p] = LUT[l3]; px[p + 1] = LUT[l3 + 1]; px[p + 2] = LUT[l3 + 2]; px[p + 3] = 255;
      }
    }
    wfOffCtx.putImageData(wfImg, 0, 0, 0, 0, cols, nchan);

    const box = { l: 64, t: 10, w: Math.max(10, w - 64 - 14), h: Math.max(10, h - 10 - 40) };
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(wfOff, 0, 0, cols, nchan, box.l, box.t, box.w, box.h);

    if (fold) {
      // divider between the two rotations
      ctx.strokeStyle = 'rgba(255,255,255,0.18)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(box.l + box.w / 2, box.t); ctx.lineTo(box.l + box.w / 2, box.t + box.h); ctx.stroke();
      ctx.setLineDash([]);
      drawAxes(ctx, box, [0, 2], [S.fmin, S.fmax], 'Pulse phase (rotations)', 'Frequency (MHz)', { yLabelOffset: 54 });
    } else {
      const tspan = S.timeCols * S.timeDecim * S.meta.tsamp_s;
      const unit = tspan < 1 ? 'ms' : 's';
      const mul = unit === 'ms' ? 1e3 : 1;
      drawAxes(ctx, box, [0, tspan * mul], [S.fmin, S.fmax], `Time (${unit}) after de-dispersion to ${S.fmax.toFixed(0)} MHz`,
        'Frequency (MHz)', { yLabelOffset: 54 });
    }
  }

  function drawProfile() {
    const { ctx, w, h } = prepCanvas(ui.profCanvas);
    const p = S.kernel.views().profile;
    const nb = S.nbins;
    robustStats(p, nb, scratch, statsTmp);
    const med = statsTmp.med, sig = statsTmp.sig > 0 ? statsTmp.sig : 1;
    let ymin = -3, ymax = 6;
    for (let i = 0; i < nb; i++) {
      const z = (p[i] - med) / sig;
      if (z > ymax) ymax = z;
      if (z < ymin) ymin = z;
    }
    ymax *= 1.08;
    const box = { l: 52, t: 10, w: Math.max(10, w - 52 - 12), h: Math.max(10, h - 10 - 40) };
    drawAxes(ctx, box, [0, 2], [ymin, ymax], 'Pulse phase', 'Amplitude (σ)', { grid: true, yLabelOffset: 42 });

    const X = (ph) => box.l + ph / 2 * box.w;
    const Y = (z) => box.t + box.h - (z - ymin) / (ymax - ymin) * box.h;
    // zero line
    ctx.strokeStyle = 'rgba(200,210,230,0.25)';
    ctx.beginPath(); ctx.moveTo(box.l, Y(0)); ctx.lineTo(box.l + box.w, Y(0)); ctx.stroke();

    ctx.save();
    ctx.beginPath(); ctx.rect(box.l, box.t, box.w, box.h); ctx.clip();
    const grad = ctx.createLinearGradient(0, box.t, 0, box.t + box.h);
    grad.addColorStop(0, 'rgba(94,200,255,0.45)');
    grad.addColorStop(1, 'rgba(94,200,255,0.02)');
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    for (let r = 0; r < 2; r++) {
      for (let i = 0; i < nb; i++) {
        const z = (p[i] - med) / sig;
        ctx.lineTo(X(r + i / nb), Y(z));
        ctx.lineTo(X(r + (i + 1) / nb), Y(z));
      }
    }
    ctx.lineTo(X(2), Y(0));
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.beginPath();
    for (let r = 0; r < 2; r++) {
      for (let i = 0; i < nb; i++) {
        const z = (p[i] - med) / sig;
        if (r === 0 && i === 0) ctx.moveTo(X(0), Y(z)); else ctx.lineTo(X(r + i / nb), Y(z));
        ctx.lineTo(X(r + (i + 1) / nb), Y(z));
      }
    }
    ctx.strokeStyle = COLORS.accent2;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();

    ctx.font = '600 13px Inter, Segoe UI, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = S.snr >= 8 ? COLORS.good : S.snr >= 5 ? COLORS.accent : COLORS.text;
    ctx.fillText(`S/N ${S.snr.toFixed(1)}  @  DM ${S.dm.toFixed(2)}`, box.l + box.w - 8, box.t + 6);
  }

  function drawDmCurve() {
    const { ctx, w, h } = prepCanvas(ui.dmCanvas);
    const n = S.curveTrials, dmMax = S.meta.dm_max;
    const py = S.meta.dm_curve_python;
    let pyMax = 0;
    if (py) for (const s of py.snr) pyMax = Math.max(pyMax, s);
    const ymax = Math.max(5, S.curveMax, S.snr) * 1.12;
    const box = { l: 52, t: 10, w: Math.max(10, w - 52 - 12), h: Math.max(10, h - 10 - 40) };
    S.dmPlotBox = box;
    drawAxes(ctx, box, [0, dmMax], [0, ymax], 'DM (pc cm⁻³)', 'Folded S/N', { grid: true, yLabelOffset: 42 });
    const X = (dm) => box.l + dm / dmMax * box.w;
    const Y = (s) => box.t + box.h - s / ymax * box.h;

    ctx.save();
    ctx.beginPath(); ctx.rect(box.l, box.t, box.w, box.h); ctx.clip();
    // Python full-observation curve, rescaled to the browser peak for shape comparison
    if (py && pyMax > 0 && S.curveMax > 0) {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = COLORS.py;
      ctx.lineWidth = 1;
      ctx.beginPath();
      const f = S.curveMax / pyMax;
      for (let i = 0; i < py.dm.length; i++) {
        if (py.dm[i] > dmMax) break;
        const x = X(py.dm[i]), y = Y(py.snr[i] * f);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // browser curve
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = X(curveDm(i)), y = Y(S.curve[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = COLORS.accent2;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    // peak marker
    const pdm = curveDm(S.curveBest);
    ctx.fillStyle = COLORS.good;
    ctx.beginPath(); ctx.arc(X(pdm), Y(S.curve[S.curveBest]), 4, 0, 2 * Math.PI); ctx.fill();
    // current DM
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(X(S.dm), box.t); ctx.lineTo(X(S.dm), box.t + box.h); ctx.stroke();
    ctx.fillStyle = COLORS.accent;
    ctx.beginPath(); ctx.arc(X(S.dm), Y(S.snr), 4.5, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();

    ctx.font = '11px Inter, Segoe UI, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = COLORS.accent2;
    ctx.fillText('— browser slice', box.l + 8, box.t + 6);
    if (py) { ctx.fillStyle = COLORS.py; ctx.fillText('- - Python full obs. (scaled)', box.l + 8, box.t + 20); }
  }

  function updateStats() {
    ui.snr.textContent = S.snr.toFixed(2);
    const sweep = K_DM * S.dm * (S.fmin ** -2 - S.fmax ** -2);
    ui.sweep.textContent = `${(sweep * 1e3).toFixed(2)} ms (${(sweep / S.meta.period_s).toFixed(2)} P)`;
    ui.kernel.textContent = `${S.kernelMs.toFixed(2)} ms`;
  }

  // ------------------------------------------------------------------------------------
  // Main loop
  // ------------------------------------------------------------------------------------
  function setDm(dm, fromSlider = false) {
    const max = S.meta.dm_max;
    S.dm = Math.min(max, Math.max(0, Number.isFinite(dm) ? dm : 0));
    if (!fromSlider) ui.slider.value = S.dm.toFixed(2);
    if (document.activeElement !== ui.input) ui.input.value = S.dm.toFixed(2);
    S.dirty = true;
  }

  function glideTo(target, ms = 750) {
    S.glide = { from: S.dm, to: target, t0: performance.now(), dur: ms };
  }

  function frame(now) {
    if (S.glide) {
      const g = S.glide;
      const u = Math.min(1, (now - g.t0) / g.dur);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      setDm(g.from + (g.to - g.from) * e);
      if (u >= 1) S.glide = null;
    }
    if (S.dirty) {
      S.dirty = false;
      computeFrame();
      drawWaterfall();
      drawProfile();
      drawDmCurve();
      updateStats();
    }
    S.fpsFrames++;
    if (now - S.fpsT0 >= 1000) {
      ui.fps.textContent = `${Math.round(S.fpsFrames * 1000 / (now - S.fpsT0))} FPS`;
      S.fpsFrames = 0;
      S.fpsT0 = now;
    }
    requestAnimationFrame(frame);
  }

  // ------------------------------------------------------------------------------------
  // UI wiring
  // ------------------------------------------------------------------------------------
  function setView(view) {
    S.view = view;
    ui.viewFold.classList.toggle('active', view === 'fold');
    ui.viewTime.classList.toggle('active', view === 'time');
    ui.windowWrap.classList.toggle('hidden', view !== 'time');
    if (view === 'fold') {
      ui.wfTitle.textContent = 'Dynamic spectrum: folded';
      ui.wfHint.textContent = 'frequency vs pulse phase (2 rotations); the sweep straightens at the true DM';
    } else {
      ui.wfTitle.textContent = 'Dynamic spectrum: time';
      ui.wfHint.textContent = 'frequency vs time, each channel shifted by its dispersion delay';
    }
    S.dirty = true;
  }

  function toggleZeroDM(on) {
    S.zeroDM = on;
    ui.zdm.checked = on;
    S.kernel.setZeroDM(on);
    recomputeCurve();
  }

  function wireUi() {
    const enable = [ui.slider, ui.input, ui.lock, ui.zero, ui.zdm, ui.viewFold, ui.viewTime, ui.windowSel, ui.binsSel];
    for (const el of enable) el.disabled = false;

    ui.slider.addEventListener('input', () => { S.glide = null; setDm(parseFloat(ui.slider.value), true); });
    ui.input.addEventListener('input', () => {
      const v = parseFloat(ui.input.value);
      if (Number.isFinite(v)) { S.glide = null; setDm(v); }
    });
    ui.input.addEventListener('change', () => { ui.input.value = S.dm.toFixed(2); });
    ui.lock.addEventListener('click', () => glideTo(curveDm(S.curveBest)));
    ui.zero.addEventListener('click', () => glideTo(0));
    ui.zdm.addEventListener('change', () => toggleZeroDM(ui.zdm.checked));
    ui.viewFold.addEventListener('click', () => setView('fold'));
    ui.viewTime.addEventListener('click', () => setView('time'));
    ui.windowSel.addEventListener('change', () => {
      S.windowPeriods = parseInt(ui.windowSel.value, 10);
      updateTimeWindow();
      S.dirty = true;
    });
    ui.binsSel.addEventListener('change', () => {
      S.nbins = parseInt(ui.binsSel.value, 10);
      recomputeCurve();
    });

    // click / drag on the DM curve
    let dragging = false;
    const dmFromEvent = (ev) => {
      const r = ui.dmCanvas.getBoundingClientRect();
      const b = S.dmPlotBox;
      if (!b) return S.dm;
      return (ev.clientX - r.left - b.l) / b.w * S.meta.dm_max;
    };
    ui.dmCanvas.addEventListener('pointerdown', (ev) => {
      dragging = true;
      ui.dmCanvas.setPointerCapture(ev.pointerId);
      S.glide = null;
      setDm(dmFromEvent(ev));
    });
    ui.dmCanvas.addEventListener('pointermove', (ev) => { if (dragging) setDm(dmFromEvent(ev)); });
    const stop = () => { dragging = false; };
    ui.dmCanvas.addEventListener('pointerup', stop);
    ui.dmCanvas.addEventListener('pointercancel', stop);

    window.addEventListener('keydown', (ev) => {
      if (ev.target === ui.input || ev.target.tagName === 'SELECT') return;
      const step = ev.shiftKey ? 1.0 : 0.1;
      if (ev.key === 'ArrowRight') { S.glide = null; setDm(S.dm + step); ev.preventDefault(); }
      else if (ev.key === 'ArrowLeft') { S.glide = null; setDm(S.dm - step); ev.preventDefault(); }
      else if (ev.key === 'l' || ev.key === 'L') glideTo(curveDm(S.curveBest));
      else if (ev.key === 'z' || ev.key === 'Z') toggleZeroDM(!S.zeroDM);
      else if (ev.key === 'v' || ev.key === 'V') setView(S.view === 'fold' ? 'time' : 'fold');
      else if (ev.key === '0') glideTo(0);
    });

    const ro = new ResizeObserver(() => { S.dirty = true; });
    for (const c of [ui.wfCanvas, ui.profCanvas, ui.dmCanvas]) ro.observe(c);
  }

  // ------------------------------------------------------------------------------------
  // Boot
  // ------------------------------------------------------------------------------------
  async function fetchOrExplain(url, kind) {
    let resp;
    try {
      resp = await fetch(url, { cache: 'no-cache' });
    } catch (err) {
      throw new Error(`Network error loading ${url}: ${err.message}`);
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
    return kind === 'json' ? resp.json() : resp.arrayBuffer();
  }

  async function boot() {
    if (location.protocol === 'file:') {
      showError('This page must be served over HTTP so it can fetch the data slice.\n\n' +
        'From the repository root run:\n  python -m http.server 8000\n' +
        'then open http://localhost:8000/web/');
      return;
    }
    let meta, buf;
    try {
      setStatus('Loading web_meta.json…');
      meta = await fetchOrExplain(META_URL, 'json');
      setStatus(`Loading web_slice.bin (${(meta.nchan * meta.nsamp * 4 / 1e6).toFixed(1)} MB)…`);
      buf = await fetchOrExplain(DATA_URL, 'bin');
    } catch (err) {
      showError(`${err.message}\n\nGenerate the slice first:\n` +
        '  python src/python/fetch_data.py\n  python src/python/pipeline.py data/raw/GBT_Lband_PSR.fil\n\n' +
        'and serve the repository root (not web/):\n  python -m http.server 8000');
      return;
    }
    const expected = meta.nchan * meta.nsamp * 4;
    if (buf.byteLength !== expected) {
      showError(`web_slice.bin is ${buf.byteLength} bytes but web_meta.json implies ${expected}.\n` +
        'Re-run the pipeline so both files come from the same run.');
      return;
    }
    S.meta = meta;

    setStatus('Initialising kernel…');
    let kernel = await createKernel();
    if (!kernel.init(meta.nchan, meta.nsamp, MAX_BINS, MAX_TRIALS, MAX_COLS)) {
      console.warn('[kernel] WASM allocation failed; falling back to JavaScript');
      kernel = new JsKernel();
      kernel.init(meta.nchan, meta.nsamp, MAX_BINS, MAX_TRIALS, MAX_COLS);
    }
    S.kernel = kernel;
    {
      const v = kernel.views();
      v.raw.set(new Float32Array(buf));
      for (let c = 0; c < meta.nchan; c++) {
        v.freq[c] = meta.freqs_mhz[c];
        v.good[c] = meta.good_channels ? (meta.good_channels[c] ? 1 : 0) : 1;
      }
    }
    buf = null;
    S.nout = kernel.configure(meta.tsamp_s, meta.period_s, meta.dm_max);
    if (S.nout <= 0) {
      showError('Slice is shorter than the dispersion sweep at dm_max; re-export with a smaller --dm-max.');
      return;
    }
    kernel.setZeroDM(true);

    S.fmin = Math.min(...meta.freqs_mhz);
    S.fmax = Math.max(...meta.freqs_mhz);
    S.nbins = Math.min(MAX_BINS, meta.nbins || 64);
    if (![...ui.binsSel.options].some((o) => parseInt(o.value, 10) === S.nbins)) {
      const opt = document.createElement('option');
      opt.value = String(S.nbins); opt.textContent = String(S.nbins);
      ui.binsSel.appendChild(opt);
    }
    ui.binsSel.value = String(S.nbins);
    rowMean = new Float64Array(meta.nchan);
    wfOff = document.createElement('canvas');
    wfOff.width = MAX_COLS;
    wfOff.height = meta.nchan;
    wfOffCtx = wfOff.getContext('2d');
    wfImg = wfOffCtx.createImageData(MAX_COLS, meta.nchan);
    updateTimeWindow();

    ui.slider.max = String(meta.dm_max);
    ui.input.max = String(meta.dm_max);
    ui.backend.textContent = kernel.backend === 'wasm' ? 'backend: WebAssembly (C++17)' : 'backend: JavaScript fallback';
    ui.backend.classList.add(kernel.backend === 'wasm' ? 'wasm' : 'js');
    ui.obsInfo.textContent =
      `${meta.source_name} · ${meta.telescope}/${meta.machine} · MJD ${meta.mjd_start.toFixed(4)} · ` +
      `${S.fmin.toFixed(0)}–${S.fmax.toFixed(0)} MHz, ${meta.nchan} ch · ` +
      `${(meta.nsamp * meta.tsamp_s).toFixed(2)} s slice @ ${(meta.tsamp_s * 1e6).toFixed(1)} µs`;
    ui.period.textContent = `${(meta.period_s * 1e3).toFixed(4)} ms`;
    ui.pydm.textContent = `${meta.dm_best.toFixed(2)}`;

    setStatus('Computing DM search curve…');
    await new Promise((r) => setTimeout(r, 0));
    recomputeCurve();

    // cross-check the browser kernel against the Python reference on the same slice
    const snrRef = kernel.fold(meta.dm_best, meta.nbins);
    const msg = `[verify] ${kernel.backend} S/N at Python DM ${meta.dm_best.toFixed(3)}: ${snrRef.toFixed(3)} ` +
      `(Python on same slice: ${meta.snr_python_slice})`;
    console.info(msg);
    ui.pydm.title = msg;
    ui.pydm.textContent = `${meta.dm_best.toFixed(2)}  (S/N ${snrRef.toFixed(1)} here / ${meta.snr_python_slice} py)`;

    wireUi();
    setView('fold');
    setDm(0);
    ui.overlay.classList.add('hidden');
    S.fpsT0 = performance.now();
    requestAnimationFrame(frame);
  }

  boot().catch((err) => {
    console.error(err);
    showError(`Unexpected error: ${err.message}`);
  });
})();

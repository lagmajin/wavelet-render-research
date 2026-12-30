// Experiment AN -- HDR tone reproduction for ray-traced linear radiance.
//
// Broadens the research line past wavelet compression/denoise: a renderer
// outputs linear HDR radiance; the final display transform must compress a
// wide dynamic range (dim indirect/albedo regions + intense specular or
// emissive highlights) to [0,1] without clipping both ends or flattening
// detail. This is a self-contained deterministic SYNTHETIC proxy (scalar
// shading, like the other 2D field experiments -- no external ray tracer, no
// measured data): piecewise albedo * smooth lighting + a bright HDR blob.
// It compares standard, exact, pointwise operators with fixed documented
// settings and reports objective clipping / region-detail statistics rather
// than claiming a single perceptual "best" (tone reproduction is aesthetic;
// there is no unique ground-truth LDR image).
//
// Read-only, no file writes. Reproduce:
//   node experiments/expAN_tone_mapping.mjs
// Captured output: results/tone_mapping.txt

import { FIELDS } from "../src/fields.mjs";

const f2 = (v) => Number(v).toFixed(2);
const f3 = (v) => Number(v).toFixed(3);

function buildHDR(N) {
  const f = FIELDS.smooth ? FIELDS.smooth.fn : Object.values(FIELDS)[0].fn;
  const P = N * N;
  const tmp = new Float64Array(P);
  let lo = Infinity, hi = -Infinity;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const v = f((c + 0.5) / N, (r + 0.5) / N);
      tmp[r * N + c] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = hi - lo || 1;
  const A = new Float64Array(P); // albedo / G-buffer-like piecewise regions
  const L = new Float64Array(P); // smooth illumination
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      const y = (r + 0.5) / N, x = (c + 0.5) / N;
      let a = 0.55;
      if (y > 0.15 && y < 0.45 && x > 0.18 && x < 0.55) a = 0.18;
      else if (y > 0.55 && y < 0.86 && x > 0.30 && x < 0.78) a = 0.88;
      const cy = 0.32, cx = 0.74, rad = 0.11;
      if ((y - cy) ** 2 + (x - cx) ** 2 < rad * rad) a = 0.92;
      A[i] = a;
      const t = (tmp[i] - lo) / span;
      L[i] = 0.45 + 0.55 * t; // [0.45,1] smooth
    }
  }
  // Linear HDR radiance: diffuse/albedo*irradiance plus an intense
  // specular/emissive blob (HDR sun / area-light / glossy peak).
  const R = new Float64Array(P);
  const hy = 0.70, hx = 0.34, w = 0.055, H = 40;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      const y = (r + 0.5) / N, x = (c + 0.5) / N;
      const diffuse = A[i] * (0.25 + 0.9 * L[i]);
      const g = Math.exp(-((y - hy) ** 2 + (x - hx) ** 2) / (2 * w * w));
      R[i] = diffuse + H * g;
    }
  }
  return { R, A, L, N, P };
}

function meanStd(arr, idx) {
  let s = 0, s2 = 0, n = 0;
  if (idx) {
    for (const i of idx) { const v = arr[i]; s += v; s2 += v * v; n++; }
  } else {
    for (let i = 0; i < arr.length; i++) { const v = arr[i]; s += v; s2 += v * v; n++; }
  }
  if (!n) return { mean: 0, std: 0, n: 0 };
  const mean = s / n;
  const vari = Math.max(0, s2 / n - mean * mean);
  return { mean, std: Math.sqrt(vari), n };
}

// Tone operators. x = exposure-scaled linear radiance. All return [0,1].
const OPS = [
  ["linear_clamp", (x) => Math.min(Math.max(x, 0), 1)],
  ["exposure_gamma", (x) => { const e = Math.min(Math.max(x, 0), 1); return Math.pow(e, 1 / 2.2); }],
  ["reinhard", (x) => x / (1 + x)],
  ["aces_filmic", (x) => Math.min(1, Math.max(0, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)))],
];

export function runExpAN({ N = 256, exposure = 1.0, key = 0.18, shadowThr = 0.15, hiThr = 5.0 } = {}) {
  const { R, P } = buildHDR(N);

  // HDR input stats + region masks (defined from linear radiance, fixed).
  let rmin = Infinity, rmax = -Infinity, rsum = 0, logSum = 0;
  const shadowIdx = [], hiIdx = [];
  for (let i = 0; i < P; i++) {
    const v = R[i];
    if (v < rmin) rmin = v;
    if (v > rmax) rmax = v;
    rsum += v;
    logSum += Math.log(1e-4 + v);
    if (v < shadowThr) shadowIdx.push(i);
    if (v > hiThr) hiIdx.push(i);
  }
  const rmean = rsum / P;
  const logAvg = Math.exp(logSum / P);

  const rows = [];
  const evaluate = (name, y) => {
    let cHi = 0, cLo = 0;
    for (let i = 0; i < P; i++) {
      if (y[i] >= 0.999) cHi++;
      if (y[i] <= 0.001) cLo++;
    }
    const glob = meanStd(y, null);
    const sh = meanStd(y, shadowIdx);
    const hi = meanStd(y, hiIdx);
    rows.push({
      op: name,
      clipHiPct: 100 * cHi / P,
      clipLoPct: 100 * cLo / P,
      yMean: glob.mean, yStd: glob.std,
      shMean: sh.mean, shStd: sh.std, shN: sh.n,
      hiMean: hi.mean, hiStd: hi.std, hiN: hi.n,
    });
  };

  // Fixed-exposure manual operators.
  for (const [name, fn] of OPS) {
    const y = new Float64Array(P);
    for (let i = 0; i < P; i++) y[i] = fn(exposure * R[i]);
    evaluate(name, y);
  }

  // Automatic Reinhard exposure from log-average luminance (camera key).
  const autoScale = key / logAvg;
  const yAuto = new Float64Array(P);
  for (let i = 0; i < P; i++) { const x = R[i] * autoScale; yAuto[i] = x / (1 + x); }
  evaluate("auto_exposure_reinhard", yAuto);

  return {
    N, P, exposure, key, shadowThr, hiThr,
    hdr: { min: rmin, max: rmax, mean: rmean, logAvg, dynamicRange: rmax / Math.max(rmin, 1e-6) },
    regions: { shadowN: shadowIdx.length, highlightN: hiIdx.length },
    autoScale,
    rows,
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAN();
  const h = r.hdr;
  console.log("$ node experiments/expAN_tone_mapping.mjs   (synthetic HDR tone-reproduction proxy; no external renderer)");
  console.log("# Linear HDR radiance = piecewise albedo * smooth lighting + intense specular/emissive blob; scalar grayscale.");
  console.log(`# N=${r.N} exposure=${r.exposure} (manual ops; linear units, no artistic grade); auto key=${r.key}; shadow R<${r.shadowThr}, highlight R>${r.hiThr}.`);
  console.log(`# HDR input: min=${f3(h.min)} max=${f2(h.max)} mean=${f3(h.mean)} logAvg=${f3(h.logAvg)} max/min=${f2(h.dynamicRange)}; shadow px=${r.regions.shadowN}, highlight px=${r.regions.highlightN}.`);
  console.log("# clipHi/clipLo=% pixels at LDR 1/0; yMean/yStd=global LDR level/contrast; sh/hi Mean/Std=LDR level and spatial variation (detail) in HDR shadow/highlight regions.");
  console.log("op clipHi% clipLo% yMean yStd shMean shStd hiMean hiStd");
  for (const x of r.rows) {
    console.log(
      `${x.op} ${f2(x.clipHiPct)} ${f2(x.clipLoPct)} ${f3(x.yMean)} ${f3(x.yStd)} ` +
      `${f3(x.shMean)}/${f3(x.shStd)}(n${x.shN}) ${f3(x.hiMean)}/${f3(x.hiStd)}(n${x.hiN})`
    );
  }
  console.log("# expAN done. Tradeoff, no single winner (fixed manual exposure=1, auto key=0.18):");
  console.log("#  clamp/gamma hard-clip the intense highlight (clipHi ~8.4%, hiStd 0); gamma lifts shadows (shMean 0.41 vs 0.14).");
  console.log("#  Reinhard avoids clipping and keeps the most highlight variation (hiStd 0.041); ACES rolls the shoulder (clip 3.5%) but the extreme H=40 peak still nears 1 (hiStd 0.003).");
  console.log(`#  Auto-exposure targets middle gray via scale=key/logAvg; here logAvg=${f3(h.logAvg)} > key=${f3(r.key)}, so scale=${f3(r.autoScale)} <1 (stops DOWN): highlight detail is preserved with 0% clipping, but the dim albedo region is darkened further (shMean 0.049). This is log-average metering bright-area/large-highlight bias; percentile/histogram or highlight-aware metering is the usual remedy.`);
  console.log("# Tone reproduction is aesthetic; metrics are clipping/detail proxies on a synthetic scalar proxy, not a perceptual quality score.");
}

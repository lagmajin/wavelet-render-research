// Experiment Q -- Wavelet Integral Skipping with a temporal weight.
//
// Target: I = integral f(x,t) w(x,t) dx dt, where w = pixel filter x shutter
// (a motion-blurred pixel value of an animated sequence). In a 3D wavelet
// basis I = sum_lambda c_lambda d_lambda. Two ways to prune the expansion at
// the same number M of kept coefficients:
//
//   plain    : keep the M largest |c_lambda| (prune by signal magnitude)
//   weighted : keep the M largest |c_lambda d_lambda| (prune by contribution
//              to the integral)
//
// The weight's coefficients d_lambda are zero or tiny on most scales (the
// filter is smooth at fine scales and the shutter is compact in time), so
// contribution-based pruning should be far better than magnitude pruning.
//
// A second part compares integral estimators at equal sample count:
//   plain MC          uniform samples of f * w
//   importance        samples from w (the natural distribution for I)
//   wavelet-pruned    estimate coefficients from uniform particles, keep the
//                     M largest |c_hat d|, sum c_hat d
//   oracle-pruned     exact coefficients, same M (truncation floor)

import { HAAR } from "../src/wavelets.mjs";
import { mwtND } from "../src/wavelets_nd.mjs";
import { sceneField } from "../src/fields.mjs";
import { mulberry32 } from "../src/rng.mjs";
import { mean, variance, logLogSlope } from "../src/metrics.mjs";

const frac = (v) => v - Math.floor(v);

function makeData(N, T, vx, vy, shutter, pixel, pixelSize) {
  const dims = [N, N, T];
  const total = N * N * T;
  const f = new Float64Array(total);
  for (let t = 0; t < T; t++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        f[(t * N + r) * N + c] = sceneField(frac((c + 0.5) / N - vx * t), frac((r + 0.5) / N - vy * t));
      }
    }
  }
  const w = new Float64Array(total);
  const shutterLen = shutter[1] - shutter[0];
  const wNorm = 1 / (shutterLen * pixelSize * pixelSize);
  for (let t = shutter[0]; t < shutter[1]; t++) {
    for (let r = pixel[1]; r < pixel[1] + pixelSize; r++) {
      for (let c = pixel[0]; c < pixel[0] + pixelSize; c++) w[(t * N + r) * N + c] = wNorm;
    }
  }
  return { dims, total, f, w };
}

function exactIntegral(N, T, vx, vy, shutter, pixel, pixelSize) {
  const Mq = 128;
  const tq = 128;
  const shutterLen = shutter[1] - shutter[0];
  const x0 = pixel[0] / N;
  const x1 = (pixel[0] + pixelSize) / N;
  const y0 = pixel[1] / N;
  const y1 = (pixel[1] + pixelSize) / N;
  let sum = 0;
  let count = 0;
  for (let ti = 0; ti < tq; ti++) {
    const t = shutter[0] + ((ti + 0.5) * shutterLen) / tq;
    for (let r = 0; r < Mq; r++) {
      const y = y0 + ((r + 0.5) * (y1 - y0)) / Mq;
      for (let cc = 0; cc < Mq; cc++) {
        const x = x0 + ((cc + 0.5) * (x1 - x0)) / Mq;
        sum += sceneField(frac(x - vx * t), frac(y - vy * t));
        count++;
      }
    }
  }
  return sum / count;
}

export function runExpQ({
  N = 64,
  T = 16,
  vx = 0.004,
  vy = 0.0024,
  shutter = [4, 12],
  pixel = [16, 16],
  pixelSize = 8,
  keeps = [1, 4, 16, 64, 256, 1024, 4096, 16384],
} = {}) {
  const { dims, total, f, w } = makeData(N, T, vx, vy, shutter, pixel, pixelSize);
  const exact = exactIntegral(N, T, vx, vy, shutter, pixel, pixelSize);

  const c = mwtND(f, dims, HAAR.h);
  const d = mwtND(w, dims, HAAR.h);

  const p = Array.from(c, (v, i) => v * d[i]);
  const I_full = p.reduce((a, b) => a + b, 0);

  let zeroD = 0;
  let tinyD = 0;
  const maxAbsD = Math.max(...Array.from(d, Math.abs));
  for (const v of d) {
    if (Math.abs(v) < 1e-14) zeroD++;
    if (Math.abs(v) < 1e-6 * maxAbsD) tinyD++;
  }

  const indices = [...p.keys()].filter((i) => i !== 0);
  const byC = [...indices].sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]));
  const byP = [...indices].sort((a, b) => Math.abs(p[b]) - Math.abs(p[a]));
  const cum = (order, M) => {
    let s = p[0];
    for (let k = 0; k < Math.min(M, order.length); k++) s += p[order[k]];
    return s;
  };
  const rows = keeps.map((M) => ({
    M,
    plain: Math.abs(cum(byC, M) - I_full) / Math.abs(I_full),
    weighted: Math.abs(cum(byP, M) - I_full) / Math.abs(I_full),
  }));

  const slopes = {
    plain: logLogSlope(rows.map((r) => r.M), rows.map((r) => r.plain)),
    weighted: logLogSlope(rows.map((r) => r.M), rows.map((r) => r.weighted)),
  };

  return { dims, total, exact, I_full, gridVsExact: Math.abs(I_full - exact) / Math.abs(exact), zeroD, tinyD, maxAbsD, rows, slopes };
}

// ---------------------------------------------------------------------------
// Estimator comparison at equal sample count.

export function runExpQEstimators({
  N = 64,
  T = 16,
  vx = 0.004,
  vy = 0.0024,
  shutter = [4, 12],
  pixel = [16, 16],
  pixelSize = 8,
  sampleCounts = [4096, 16384],
  seeds = 100,
  keeps = [1, 4, 16, 64, 256, 1024],
} = {}) {
  const { dims, total, f, w } = makeData(N, T, vx, vy, shutter, pixel, pixelSize);
  const exact = exactIntegral(N, T, vx, vy, shutter, pixel, pixelSize);
  const cTrue = mwtND(f, dims, HAAR.h);
  const d = mwtND(w, dims, HAAR.h);
  const pTrue = Array.from(cTrue, (v, i) => v * d[i]);
  const Ifull = pTrue.reduce((a, b) => a + b, 0);
  const orderTrue = [...pTrue.keys()].filter((i) => i !== 0).sort((a, b) => Math.abs(pTrue[b]) - Math.abs(pTrue[a]));
  const oracleCum = (M) => {
    let s = pTrue[0];
    for (let k = 0; k < Math.min(M, orderTrue.length); k++) s += pTrue[orderTrue[k]];
    return Math.abs(s - Ifull) / Math.abs(Ifull);
  };

  const shutterLen = shutter[1] - shutter[0];
  const wNorm = 1 / (shutterLen * pixelSize * pixelSize);
  const wAt = (x, y, t) =>
    x >= pixel[0] / N && x < (pixel[0] + pixelSize) / N &&
    y >= pixel[1] / N && y < (pixel[1] + pixelSize) / N &&
    t >= shutter[0] && t < shutter[1]
      ? wNorm
      : 0;

  const out = [];
  for (const S of sampleCounts) {
    const plainVals = [];
    const isVals = [];
    const pruned = Object.fromEntries(keeps.map((k) => [k, []]));
    for (let s = 0; s < seeds; s++) {
      const rng = mulberry32(3000 + s);
      // Uniform particles -> weighted coefficient estimate.
      const hist = new Float64Array(total);
      let plain = 0;
      for (let i = 0; i < S; i++) {
        const x = rng();
        const y = rng();
        const t = rng() * T;
        const v = sceneField(frac(x - vx * t), frac(y - vy * t));
        plain += v * wAt(x, y, t);
        const ti = Math.min(T - 1, Math.floor(t));
        const r = Math.min(N - 1, Math.floor(y * N));
        const c = Math.min(N - 1, Math.floor(x * N));
        hist[(ti * N + r) * N + c] += v / S;
      }
      plainVals.push(plain);
      const cHat = mwtND(hist, dims, HAAR.h);
      const pHat = Array.from(cHat, (v, i) => v * d[i]);
      const order = [...pHat.keys()].filter((i) => i !== 0).sort((a, b) => Math.abs(pHat[b]) - Math.abs(pHat[a]));
      for (const M of keeps) {
        let sum = pHat[0];
        for (let k = 0; k < Math.min(M, order.length); k++) sum += pHat[order[k]];
        pruned[M].push(sum);
      }
      // Importance sampling from w.
      let isSum = 0;
      for (let i = 0; i < S; i++) {
        const x = (pixel[0] + rng() * pixelSize) / N;
        const y = (pixel[1] + rng() * pixelSize) / N;
        const t = shutter[0] + rng() * shutterLen;
        isSum += sceneField(frac(x - vx * t), frac(y - vy * t));
      }
      isVals.push(isSum / S);
    }
    const stats = (vals) => {
      const m = mean(vals);
      return { mean: m, variance: variance(vals), mse: mean(vals.map((v) => (v - exact) ** 2)) };
    };
    out.push({
      samples: S,
      exact,
      plain: stats(plainVals),
      importance: stats(isVals),
      pruned: keeps.map((M) => ({ M, ...stats(pruned[M]), oracle: oracleCum(M) })),
    });
  }
  return { dims, sampleCounts, seeds, keeps, rows: out };
}

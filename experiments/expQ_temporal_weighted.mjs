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

import { HAAR } from "../src/wavelets.mjs";
import { mwtND } from "../src/wavelets_nd.mjs";
import { sceneField } from "../src/fields.mjs";
import { logLogSlope } from "../src/metrics.mjs";

const frac = (v) => v - Math.floor(v);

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

  const c = mwtND(f, dims, HAAR.h);
  const d = mwtND(w, dims, HAAR.h);

  // Exact quadrature over the pixel and the shutter interval.
  const Mq = 128;
  const tq = 128;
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
  const exact = sum / count;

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

  const errPlain = rows.map((r) => r.plain);
  const errWeighted = rows.map((r) => r.weighted);
  const slopes = {
    plain: logLogSlope(rows.map((r) => r.M), errPlain),
    weighted: logLogSlope(rows.map((r) => r.M), errWeighted),
  };

  return { dims, total, exact, I_full, gridVsExact: Math.abs(I_full - exact) / Math.abs(exact), zeroD, tinyD, maxAbsD, rows, slopes };
}

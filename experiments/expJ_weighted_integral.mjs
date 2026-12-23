// Experiment J -- Wavelet Integral Skipping for weighted integrals.
//
// Target: I = integral f * w, e.g. a pixel value with a pixel filter w.
// In an orthonormal wavelet basis I = sum_lambda c_lambda d_lambda with
// d_lambda = <w, psi_lambda>. The filter is smooth at scales finer than its
// support, so its fine-scale coefficients vanish: all fine-scale coefficients
// of f are annihilated by w and can be skipped exactly.
//
// The experiment:
//   1. analyses a dyadic box filter and a Gaussian filter in the Haar basis,
//      reporting the contribution of each level to I;
//   2. compares truncated sums with the exact integral (dense quadrature);
//   3. compares integral estimators at equal sample count: plain global MC,
//      importance sampling from w, and the pixel block mean (the level-J
//      approximation coefficient, i.e. all finer details skipped).

import { HAAR, dwt2 } from "../src/wavelets.mjs";
import { sceneField } from "../src/fields.mjs";
import { mulberry32 } from "../src/rng.mjs";
import { mean, variance } from "../src/metrics.mjs";

const N = 128;
const LEVELS = 6; // approximation block is 2x2
const DENSE = 512;
const PIXEL_LEVEL = 4; // pixel = 8x8 cells; in the wavelet layout that is level 2 (support 2^(lev+1))

function sampleImage(fn) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) img[r * N + c] = fn((c + 0.5) / N, (r + 0.5) / N);
  }
  return img;
}

// Signed contribution of each detail level and of the approximation block.
function levelSums(c, d) {
  const e = new Float64Array(LEVELS);
  for (let lev = 0; lev < LEVELS; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    let s = 0;
    for (let r = half; r < M; r++) for (let x = 0; x < half; x++) s += c[r * N + x] * d[r * N + x];
    for (let r = 0; r < half; r++) for (let x = half; x < M; x++) s += c[r * N + x] * d[r * N + x];
    for (let r = half; r < M; r++) for (let x = half; x < M; x++) s += c[r * N + x] * d[r * N + x];
    e[lev] = s;
  }
  const K = N >> LEVELS;
  let approx = 0;
  for (let r = 0; r < K; r++) for (let x = 0; x < K; x++) approx += c[r * N + x] * d[r * N + x];
  return { e, approx };
}

export function runExpJ({ samples = 4096, seeds = 300, pixel = [8, 8] } = {}) {
  const bs = N >> PIXEL_LEVEL;
  const area = (bs / N) ** 2;
  const [pr, pc] = pixel;

  const fImg = sampleImage(sceneField);

  const boxImg = new Float64Array(N * N);
  const gaussImg = new Float64Array(N * N);
  const sigma = 1 / 32;
  const norm = 1 / (2 * Math.PI * sigma * sigma);
  const cx = (pc + 0.5) * bs;
  const cy = (pr + 0.5) * bs;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      if (r >= pr * bs && r < (pr + 1) * bs && c >= pc * bs && c < (pc + 1) * bs) boxImg[r * N + c] = 1 / area;
      const dx = (c + 0.5 - cx) / N;
      const dy = (r + 0.5 - cy) / N;
      gaussImg[r * N + c] = norm * Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
    }
  }

  // Exact integrals by dense quadrature.
  const exact = (wFn) => {
    let s = 0;
    let sw = 0;
    for (let r = 0; r < DENSE; r++) {
      for (let c = 0; c < DENSE; c++) {
        const x = (c + 0.5) / DENSE;
        const y = (r + 0.5) / DENSE;
        const w = wFn(x, y);
        s += sceneField(x, y) * w;
        sw += w;
      }
    }
    return s / (DENSE * DENSE) / (sw / (DENSE * DENSE));
  };
  const exactBox = exact((x, y) => (x >= pc * bs / N && x < (pc + 1) * bs / N && y >= pr * bs / N && y < (pr + 1) * bs / N ? 1 : 0));
  const exactGauss = exact((x, y) => Math.exp(-((x - cx / N) ** 2 + (y - cy / N) ** 2) / (2 * sigma * sigma)));

  // Wavelet analysis of the filters and of f.
  const cF = dwt2(fImg, N, LEVELS, HAAR.h);
  const filters = [
    ["box (dyadic pixel)", boxImg, exactBox],
    ["Gaussian (sigma=1/32)", gaussImg, exactGauss],
  ].map(([name, wImg, exactValue]) => {
    const dW = dwt2(wImg, N, LEVELS, HAAR.h);
    const { e, approx } = levelSums(cF, dW);
    // Truncated sums keeping levels >= L (coarser than L).
    const truncation = [];
    let full = approx;
    for (let lev = 0; lev < LEVELS; lev++) full += e[lev];
    for (let L = 0; L <= LEVELS; L++) {
      let s = approx;
      for (let lev = L; lev < LEVELS; lev++) s += e[lev];
      truncation.push({ minLevel: L, value: s, relError: Math.abs(s - full) / Math.abs(full) });
    }
    return {
      name,
      exactValue,
      denseVsWavelet: Math.abs(full / (N * N) - exactValue),
      levelContribution: Array.from(e),
      levelAbsContribution: Array.from(e, Math.abs),
      approx,
      truncation,
    };
  });

  // Estimators at equal sample count (the box pixel).
  const boxSamples = [];
  const boxBlock = [];
  const boxImportance = [];
  for (let s = 0; s < seeds; s++) {
    const rng = mulberry32(4000 + s);
    let plainSum = 0;
    let inSum = 0;
    let inCount = 0;
    for (let i = 0; i < samples; i++) {
      const x = rng();
      const y = rng();
      const inside = x >= pc * bs / N && x < (pc + 1) * bs / N && y >= pr * bs / N && y < (pr + 1) * bs / N;
      if (inside) {
        const v = sceneField(x, y);
        plainSum += v / area;
        inSum += v;
        inCount++;
      }
    }
    boxSamples.push(plainSum / samples);
    boxBlock.push(inCount > 0 ? inSum / inCount : 0.5);
    let imp = 0;
    for (let i = 0; i < samples; i++) {
      imp += sceneField((pc + rng()) * bs / N, (pr + rng()) * bs / N);
    }
    boxImportance.push(imp / samples);
  }

  const estimatorComparison = {
    exact: exactBox,
    plain: { mean: mean(boxSamples), variance: variance(boxSamples) },
    blockMean: { mean: mean(boxBlock), variance: variance(boxBlock) },
    importance: { mean: mean(boxImportance), variance: variance(boxImportance) },
    coefficientCount: { level4: (N >> 4) ** 2, full: N * N },
  };

  return { N, LEVELS, PIXEL_LEVEL, samples, seeds, filters, estimatorComparison };
}

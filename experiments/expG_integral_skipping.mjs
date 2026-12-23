// Experiment G -- Wavelet Integral Skipping.
//
// The integral functional annihilates every detail wavelet:
//     ∫ ψ_{j,k}(x) dx = 0   =>   ∫ f = ∫ (Haar approximation of f at any level).
// Consequently, when the target is I = ∫ f, all detail coefficients can be
// skipped exactly: they carry zero integral. What remains is estimating the
// coarse block means, whose stratified estimator has variance
//     Σ_b A_b^2 σ_b^2 / n_b = (1 - ρ²) Var(f) / N    (n_b ∝ A_b),
// strictly below plain Monte Carlo's Var(f)/N.
//
// This experiment (1) verifies the annihilation identity numerically on random
// detail subsets and (2) measures the variance reduction of the block-mean
// integral against plain MC, comparing with the exact (1 - ρ²).

import { HAAR, D4, dwt2, idwt2, approxMask } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { mulberry32 } from "../src/rng.mjs";
import { mean, variance } from "../src/metrics.mjs";

const DENSE = 512;

function denseRho2(field, levels) {
  const vals = new Float64Array(DENSE * DENSE);
  for (let r = 0; r < DENSE; r++) {
    for (let c = 0; c < DENSE; c++) vals[r * DENSE + c] = field((c + 0.5) / DENSE, (r + 0.5) / DENSE);
  }
  const vf = variance(vals);
  const out = {};
  for (const level of levels) {
    const B = 1 << level;
    const bs = DENSE / B;
    const g = new Float64Array(DENSE * DENSE);
    for (let br = 0; br < B; br++) {
      for (let bc = 0; bc < B; bc++) {
        let s = 0;
        for (let r = 0; r < bs; r++) for (let c = 0; c < bs; c++) s += vals[(br * bs + r) * DENSE + bc * bs + c];
        const m = s / (bs * bs);
        for (let r = 0; r < bs; r++) for (let c = 0; c < bs; c++) g[(br * bs + r) * DENSE + bc * bs + c] = m;
      }
    }
    out[level] = variance(g) / vf;
  }
  return out;
}

export function runExpG({
  N = 16384,
  seeds = 400,
  levels = [1, 2, 3, 4, 5],
  fieldName = "scene",
  imgN = 256,
  imgLevels = 6,
  trials = 100,
} = {}) {
  const field = FIELDS[fieldName].fn;

  // ---- (1) annihilation identity: random detail subsets do not change I ----
  const img = new Float64Array(imgN * imgN);
  for (let r = 0; r < imgN; r++) {
    for (let c = 0; c < imgN; c++) img[r * imgN + c] = field((c + 0.5) / imgN, (r + 0.5) / imgN);
  }
  const identity = [];
  for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
    const coefs = dwt2(img, imgN, imgLevels, bank.h);
    const mask = approxMask(imgN, imgLevels);
    const baseCoefs = new Float64Array(coefs.length);
    for (let i = 0; i < coefs.length; i++) if (mask[i]) baseCoefs[i] = coefs[i];
    const baseMean = mean(idwt2(baseCoefs, imgN, imgLevels, bank.h));
    let maxDeviation = 0;
    for (let t = 0; t < trials; t++) {
      const rng = mulberry32(500 + t);
      const mixed = Float64Array.from(baseCoefs);
      for (let i = 0; i < coefs.length; i++) if (!mask[i] && rng() < 0.5) mixed[i] = coefs[i];
      maxDeviation = Math.max(maxDeviation, Math.abs(mean(idwt2(mixed, imgN, imgLevels, bank.h)) - baseMean));
    }
    identity.push({ bank: bankName, maxDeviation, trials });
  }

  // ---- (2) variance reduction of the block-mean integral -------------------
  const plain = [];
  const block = Object.fromEntries(levels.map((l) => [l, []]));
  for (let s = 0; s < seeds; s++) {
    const rng = mulberry32(9000 + s);
    const vals = new Float64Array(N);
    const px = new Float64Array(N);
    const py = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      px[i] = rng();
      py[i] = rng();
      vals[i] = field(px[i], py[i]);
    }
    plain.push(mean(vals));
    const overall = mean(vals);
    for (const level of levels) {
      const B = 1 << level;
      const sums = new Float64Array(B * B);
      const counts = new Int32Array(B * B);
      for (let i = 0; i < N; i++) {
        const bi = ((py[i] * B) | 0) * B + ((px[i] * B) | 0);
        sums[bi] += vals[i];
        counts[bi]++;
      }
      let I = 0;
      for (let k = 0; k < sums.length; k++) I += (counts[k] ? sums[k] / counts[k] : overall) / sums.length;
      block[level].push(I);
    }
  }
  const varPlain = variance(plain);
  const varRatio = {};
  for (const l of levels) varRatio[l] = variance(block[l]) / varPlain;

  return {
    field: fieldName,
    N,
    seeds,
    levels,
    identity,
    varPlain,
    varRatio,
    rho2Exact: denseRho2(field, levels),
  };
}

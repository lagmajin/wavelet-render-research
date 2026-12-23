// Experiment D -- wavelet shrinkage / denoising.
//
// Model: y = f + noise, noise ~ N(0, sigma^2) i.i.d. per pixel. In an
// orthonormal wavelet basis the noise stays i.i.d. N(0, sigma^2) on the
// coefficients, so thresholding is a clean statistical problem.
//
// Thresholds compared:
//   universal  tau = sigma * sqrt(2 ln P)          (Donoho & Johnstone 1994)
//   SURE       tau minimising Stein's unbiased risk estimate (soft only)
//   oracle     tau minimising the true coefficient-domain MSE
//
// Because the transform is orthonormal, MSE in the image domain equals MSE
// in the coefficient domain, so the oracles need no reconstruction.

import { HAAR, D4, dwt2, approxMask } from "../src/wavelets.mjs";
import { sceneField } from "../src/fields.mjs";
import { mulberry32 } from "../src/rng.mjs";

const TAU_GRID = 250;

function addGaussianNoise(img, sigma, seed) {
  const rng = mulberry32(seed);
  const out = Float64Array.from(img);
  let i = 0;
  while (i < out.length) {
    let u = rng();
    while (u <= 0) u = rng();
    const v = rng();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] += sigma * r * Math.cos(2 * Math.PI * v);
    if (i + 1 < out.length) out[i + 1] += sigma * r * Math.sin(2 * Math.PI * v);
    i += 2;
  }
  return out;
}

function threshold(coefs, mask, tau, mode) {
  const out = Float64Array.from(coefs);
  for (let i = 0; i < out.length; i++) {
    if (mask[i]) continue;
    const v = out[i];
    if (mode === "hard") {
      if (Math.abs(v) <= tau) out[i] = 0;
    } else {
      const mag = Math.max(Math.abs(v) - tau, 0);
      out[i] = Math.sign(v) * mag;
    }
  }
  return out;
}

// SURE for soft thresholding on the details (the approximation block is kept).
function sureSoft(coefs, mask, sigma, tau) {
  let sure = 0;
  for (let i = 0; i < coefs.length; i++) {
    if (mask[i]) continue;
    const y = coefs[i];
    sure += sigma * sigma - 2 * sigma * sigma * (Math.abs(y) <= tau ? 1 : 0) + Math.min(y * y, tau * tau);
  }
  return sure;
}

function coefMSE(coefs, clean, mask) {
  let s = 0;
  for (let i = 0; i < coefs.length; i++) s += (coefs[i] - clean[i]) ** 2;
  return s / coefs.length;
}

export function runExpD({ N = 128, levels = 4, sigmas = [0.02, 0.05, 0.1], seeds = 5 } = {}) {
  const clean = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) clean[r * N + c] = sceneField((c + 0.5) / N, (r + 0.5) / N);
  }

  const rows = [];
  for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
    const cleanCoefs = dwt2(clean, N, levels, bank.h);
    const mask = approxMask(N, levels);
    for (const sigma of sigmas) {
      const acc = {
        universalHard: 0,
        universalSoft: 0,
        sureSoft: 0,
        oracleSoft: 0,
        oracleHard: 0,
        tauSure: 0,
        tauOracle: 0,
      };
      for (let s = 0; s < seeds; s++) {
        const noisy = addGaussianNoise(clean, sigma, 7000 + s);
        const coefs = dwt2(noisy, N, levels, bank.h);
        const maxTau = 5 * sigma;
        const taus = Array.from({ length: TAU_GRID }, (_, i) => (i / (TAU_GRID - 1)) * maxTau);

        let bestSure = { v: Infinity, tau: 0 };
        let bestOracleSoft = { v: Infinity, tau: 0 };
        let bestOracleHard = { v: Infinity, tau: 0 };
        for (const tau of taus) {
          const sv = sureSoft(coefs, mask, sigma, tau);
          if (sv < bestSure.v) bestSure = { v: sv, tau };
          const soft = threshold(coefs, mask, tau, "soft");
          const ms = coefMSE(soft, cleanCoefs, mask);
          if (ms < bestOracleSoft.v) bestOracleSoft = { v: ms, tau };
          const hard = threshold(coefs, mask, tau, "hard");
          const mh = coefMSE(hard, cleanCoefs, mask);
          if (mh < bestOracleHard.v) bestOracleHard = { v: mh, tau };
        }

        const tauU = sigma * Math.sqrt(2 * Math.log(N * N));
        acc.universalHard += coefMSE(threshold(coefs, mask, tauU, "hard"), cleanCoefs, mask);
        acc.universalSoft += coefMSE(threshold(coefs, mask, tauU, "soft"), cleanCoefs, mask);
        acc.sureSoft += coefMSE(threshold(coefs, mask, bestSure.tau, "soft"), cleanCoefs, mask);
        acc.oracleSoft += bestOracleSoft.v;
        acc.oracleHard += bestOracleHard.v;
        acc.tauSure += bestSure.tau;
        acc.tauOracle += bestOracleSoft.tau;
      }
      const inv = 1 / seeds;
      rows.push({
        bank: bankName,
        sigma,
        universalHard: acc.universalHard * inv,
        universalSoft: acc.universalSoft * inv,
        sureSoft: acc.sureSoft * inv,
        oracleSoft: acc.oracleSoft * inv,
        oracleHard: acc.oracleHard * inv,
        tauSureOverSigma: (acc.tauSure * inv) / sigma,
        tauOracleOverSigma: (acc.tauOracle * inv) / sigma,
        tauUniversalOverSigma: Math.sqrt(2 * Math.log(N * N)),
      });
    }
  }
  return { N, levels, sigmas, seeds, rows };
}

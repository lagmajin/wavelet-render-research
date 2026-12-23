// Experiment O -- Wavelet x Monte Carlo, coefficient-wise importance sampling.
//
// Each coefficient is estimated separately:
//   c_lambda = <f, psi_lambda> = ||psi_lambda||_1 * E_{q_lambda}[f * sign(psi_lambda)],
//   q_lambda = |psi_lambda| / ||psi_lambda||_1  (uniform on the support),
//   c_hat = ||psi_lambda||_1 * (1/n_lambda) * sum f(x_i) sign(psi_lambda(x_i)).
//
// ||psi_lambda||_1 = s/N for a Haar wavelet with s x s support. Samples are
// allocated across coefficients proportionally to the estimated standard
// deviation sigma_lambda (the variance-optimal allocation for a fixed set).
//
// Variants at equal total budget:
//   is-all        estimate every coefficient
//   is-threshold  allocate only to coefficients that are significant in a
//                 pilot pass, then threshold the final estimates
//   is-oracle     allocate only to the true top-M coefficients (same count M
//                 as is-threshold): an upper bound on selection quality
//   adaptive      the quadtree sampler of experiment B
//
// Comparison metric: RMSE of the reconstructed 128x128 image against the
// 512x512 ground truth.

import { HAAR, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { mulberry32 } from "../src/rng.mjs";
import { mean } from "../src/metrics.mjs";
import { adaptiveRender, groundTruth, mseGT } from "./expB_adaptive_sampling.mjs";

const PIXEL_LEVEL = 7;

function makeCoefficients(N, levels) {
  const list = [];
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    const s = 2 ** (lev + 1);
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < M; c++) {
        if (r < half && c < half) continue;
        const signs = new Float64Array(4);
        for (let q = 0; q < 4; q++) {
          const dr = q >> 1;
          const dc = q & 1;
          signs[q] = (r >= half ? (dr === 0 ? 1 : -1) : 1) * (c >= half ? (dc === 0 ? 1 : -1) : 1);
        }
        list.push({
          lev,
          idx: r * N + c,
          oy: (r % half) * s,
          ox: (c % half) * s,
          s,
          amp: s,
          signs,
          n: 0,
          sum: 0,
          sumSq: 0,
        });
      }
    }
  }
  const K = N >> levels;
  const sA = 1 << levels;
  for (let r = 0; r < K; r++) {
    for (let c = 0; c < K; c++) {
      list.push({
        lev: levels,
        idx: r * N + c,
        oy: r * sA,
        ox: c * sA,
        s: sA,
        amp: sA,
        signs: Float64Array.from([1, 1, 1, 1]),
        n: 0,
        sum: 0,
        sumSq: 0,
      });
    }
  }
  return list;
}

function draw(coeff, field, rng, N) {
  const q = (rng() * 4) | 0;
  const dr = q >> 1;
  const dc = q & 1;
  const halfS = coeff.s / 2;
  const x = (coeff.ox + dc * halfS + rng() * halfS) / N;
  const y = (coeff.oy + dr * halfS + rng() * halfS) / N;
  const v = field(x, y) * coeff.signs[q];
  coeff.n++;
  coeff.sum += v;
  coeff.sumSq += v * v;
}

function sigmaSq(coeff) {
  if (coeff.n < 2) return 0;
  const m = coeff.sum / coeff.n;
  const unbiased = (coeff.sumSq - coeff.n * m * m) / (coeff.n - 1);
  return coeff.amp * coeff.amp * Math.max(0, unbiased);
}

function estimate(coeff) {
  return coeff.n > 0 ? coeff.amp * (coeff.sum / coeff.n) : 0;
}

export function runExpO({ N = 128, levels = 6, budgets = [65536, 131072], seeds = [0, 1, 2] } = {}) {
  const rows = [];
  for (const fname of ["scene", "smooth"]) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    const clean = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) clean[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);
    const cleanCoefs = dwt2(clean, N, levels, HAAR.h);

    for (const budget of budgets) {
      const perSeed = { isAll: [], isThreshold: [], isOracle: [], m: [] };
      const adaptive = [];
      for (const seed of seeds) {
        const rng = mulberry32(500 + seed);
        const coeffs = makeCoefficients(N, levels);
        const P = coeffs.length;
        const n0 = Math.max(2, Math.floor((0.5 * budget) / P));
        for (const coeff of coeffs) for (let i = 0; i < n0; i++) draw(coeff, field, rng, N);

        // Pooled sigma per level group.
        const groupSigma = new Map();
        for (const coeff of coeffs) {
          const key = coeff.lev;
          const cur = groupSigma.get(key) ?? { sum: 0, count: 0 };
          cur.sum += sigmaSq(coeff);
          cur.count++;
          groupSigma.set(key, cur);
        }
        for (const [key, g] of groupSigma) groupSigma.set(key, Math.sqrt(g.sum / g.count));

        const pilotEstimate = coeffs.map((coeff) => estimate(coeff));
        const pilotNoise = coeffs.map((coeff) => coeff.amp * Math.sqrt(Math.max(sigmaSq(coeff), 1e-30) / Math.max(coeff.n, 1)));
        const significant = coeffs.map((_, i) => Math.abs(pilotEstimate[i]) > 2 * pilotNoise[i]);
        const M = significant.reduce((a, b) => a + (b ? 1 : 0), 0);
        perSeed.m.push(M);

        // Oracle support: true top-M coefficients.
        const order = [...cleanCoefs.keys()].sort((a, b) => Math.abs(cleanCoefs[b]) - Math.abs(cleanCoefs[a]));
        const oracleSet = new Uint8Array(N * N);
        for (let k = 0; k < M; k++) oracleSet[order[k]] = 1;

        const allocate = (activeMask, extraBudget) => {
          const weights = coeffs.map((coeff, i) =>
            activeMask[i] ? Math.max(groupSigma.get(coeff.lev), 1e-12) : 0,
          );
          const totalW = weights.reduce((a, b) => a + b, 0);
          if (totalW === 0) return;
          const counts = weights.map((w) => Math.floor((extraBudget * w) / totalW));
          let rem = extraBudget - counts.reduce((a, b) => a + b, 0);
          const orderW = weights.map((w, i) => [w, i]).sort((p, q) => q[0] - p[0]);
          for (let k = 0; rem > 0; k = (k + 1) % orderW.length) {
            if (orderW[k][0] === 0) continue;
            counts[orderW[k][1]]++;
            rem--;
          }
          coeffs.forEach((coeff, i) => {
            for (let t = 0; t < counts[i]; t++) draw(coeff, field, rng, N);
          });
        };

        const extra = budget - coeffs.reduce((a, b) => a + b.n, 0);

        // is-all: allocate everywhere.
        {
          const all = new Uint8Array(P).fill(1);
          const snapshot = coeffs.map((c) => ({ n: c.n, sum: c.sum, sumSq: c.sumSq }));
          allocate(all, extra);
          const rec = new Float64Array(N * N);
          for (const coeff of coeffs) rec[coeff.idx] = estimate(coeff);
          perSeed.isAll.push(Math.sqrt(mseGT(idwt2(rec, N, levels, HAAR.h), gt)));
          coeffs.forEach((c, i) => Object.assign(c, snapshot[i]));
        }

        // is-threshold: allocate to pilot-significant coefficients, then threshold.
        {
          const active = new Uint8Array(P);
          coeffs.forEach((_, i) => (active[i] = significant[i] ? 1 : 0));
          const snapshot = coeffs.map((c) => ({ n: c.n, sum: c.sum, sumSq: c.sumSq }));
          allocate(active, extra);
          const rec = new Float64Array(N * N);
          coeffs.forEach((coeff, i) => {
            const est = estimate(coeff);
            const noise = coeff.amp * Math.sqrt(Math.max(sigmaSq(coeff), 1e-30) / Math.max(coeff.n, 1));
            rec[coeff.idx] = Math.abs(est) > 2 * noise ? est : 0;
          });
          perSeed.isThreshold.push(Math.sqrt(mseGT(idwt2(rec, N, levels, HAAR.h), gt)));
          coeffs.forEach((c, i) => Object.assign(c, snapshot[i]));
        }

        // is-oracle: allocate to the true top-M set, threshold by the same rule.
        {
          const active = new Uint8Array(P);
          coeffs.forEach((coeff, i) => (active[i] = oracleSet[coeff.idx] ? 1 : 0));
          allocate(active, extra);
          const rec = new Float64Array(N * N);
          coeffs.forEach((coeff) => {
            const est = estimate(coeff);
            const noise = coeff.amp * Math.sqrt(Math.max(sigmaSq(coeff), 1e-30) / Math.max(coeff.n, 1));
            rec[coeff.idx] = Math.abs(est) > 2 * noise ? est : 0;
          });
          perSeed.isOracle.push(Math.sqrt(mseGT(idwt2(rec, N, levels, HAAR.h), gt)));
        }

        adaptive.push(Math.sqrt(mseGT(adaptiveRender(field, budget, 100 + seed).img, gt)));
      }
      const avg = (xs) => mean(xs);
      rows.push({
        field: fname,
        budget,
        seeds,
        isAll: avg(perSeed.isAll),
        isThreshold: avg(perSeed.isThreshold),
        isOracle: avg(perSeed.isOracle),
        keptCount: avg(perSeed.m),
        adaptive: avg(adaptive),
      });
    }
  }
  return { N, levels, budgets, rows };
}

// Experiment N -- Wavelet x Low Rank.
//
// At each wavelet subband the coefficients form a square matrix. Two ways to
// spend the same coefficient budget K:
//
//   M-term : keep the K largest detail coefficients across all subbands
//            (no structural assumption)
//   low-rank: keep rank r in the subband's SVD, A_r = A V_r V_r^T, at a cost
//            of r(2n+1) coefficients per subband (U, Sigma, V), allocated
//            greedily by singular-value energy per coefficient
//
// The approximation subband is always kept in full in both schemes. The
// comparison shows where low-rank structure beats pure sparsity: subbands
// with fast singular-value decay (smooth, correlated content) rather than
// isolated edges.

import { HAAR, D4, dwt2, idwt2, rankDetails, composeKept, approxMask, l2sq } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { eigenSym } from "../src/linalg.mjs";

function gatherSubbands(coefs, N, levels) {
  const subs = [];
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    for (const [kind, r0, c0] of [
      ["v", half, 0],
      ["h", 0, half],
      ["d", half, half],
    ]) {
      subs.push({ lev, kind, r0, c0, size: half, m: extract(coefs, N, r0, c0, half) });
    }
  }
  const K = N >> levels;
  subs.push({ lev: levels, kind: "a", r0: 0, c0: 0, size: K, m: extract(coefs, N, 0, 0, K) });
  return subs;
}

function extract(coefs, N, r0, c0, size) {
  return Array.from({ length: size }, (_, i) =>
    Float64Array.from({ length: size }, (_, j) => coefs[(r0 + i) * N + c0 + j]),
  );
}

// SVD of a square matrix via the eigen-decomposition of A^T A.
function analyzeSubband(sub) {
  const n = sub.size;
  const A = sub.m;
  const G = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += A[k][i] * A[k][j];
      G[i][j] = s;
      G[j][i] = s;
    }
  }
  const { values, vectors } = eigenSym(G);
  const order = [...values.keys()].sort((a, b) => values[b] - values[a]);
  const sigma = order.map((i) => Math.sqrt(Math.max(0, values[i])));
  const modes = order.map((i) => vectors.map((row) => row[i]));
  return { ...sub, sigma, modes };
}

function reconstructSubband(sub, r) {
  const n = sub.size;
  const A = sub.m;
  const out = Array.from({ length: n }, () => new Float64Array(n));
  for (let j = 0; j < r; j++) {
    const v = sub.modes[j];
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += A[i][k] * v[k];
      w[i] = s;
    }
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) out[i][k] += w[i] * v[k];
  }
  return out;
}

function relError(rec, ref2) {
  let e = 0;
  for (let i = 0; i < rec.length; i++) e += (rec[i] - ref2[i]) ** 2;
  return Math.sqrt(e);
}

export function runExpN({ N = 128, levels = 4, budgets = [32, 64, 128, 256, 512, 1024, 2048] } = {}) {
  const rows = [];
  for (const [fname, field] of Object.entries(FIELDS).slice(0, 2)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = field.fn((c + 0.5) / N, (r + 0.5) / N);
    const energy = l2sq(img);
    for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const ranked = rankDetails(coefs, N, levels);
      const mask = approxMask(N, levels);
      const subs = gatherSubbands(coefs, N, levels).map((s) => (s.kind === "a" ? s : analyzeSubband(s)));

      for (const K of budgets) {
        // ---- M-term ----
        const recM = idwt2(composeKept(coefs, N, levels, ranked, K), N, levels, bank.h);
        const mTerm = relError(recM, img) / Math.sqrt(energy);

        // ---- low-rank allocation ----
        const ranks = new Array(subs.length).fill(0);
        let cost = 0;
        for (;;) {
          let best = -1;
          let bestGain = 0;
          for (let s = 0; s < subs.length; s++) {
            const sub = subs[s];
            if (sub.kind === "a" || ranks[s] >= sub.size) continue;
            const gain = sub.sigma[ranks[s]] ** 2 / (2 * sub.size + 1);
            if (gain > bestGain) {
              bestGain = gain;
              best = s;
            }
          }
          if (best < 0 || cost + (2 * subs[best].size + 1) > K) break;
          ranks[best]++;
          cost += 2 * subs[best].size + 1;
        }
        const recCoefs = new Float64Array(N * N);
        for (let i = 0; i < recCoefs.length; i++) if (mask[i]) recCoefs[i] = coefs[i];
        for (let s = 0; s < subs.length; s++) {
          const sub = subs[s];
          if (sub.kind === "a") continue;
          const approxM = reconstructSubband(sub, ranks[s]);
          for (let i = 0; i < sub.size; i++) {
            for (let j = 0; j < sub.size; j++) recCoefs[(sub.r0 + i) * N + sub.c0 + j] = approxM[i][j];
          }
        }
        const recL = idwt2(recCoefs, N, levels, bank.h);
        const lowRank = relError(recL, img) / Math.sqrt(energy);

        rows.push({ field: fname, bank: bankName, budget: K, mTerm, lowRank, lowRankCost: cost, ranks: ranks.slice() });
      }
    }
  }
  return { N, levels, budgets, rows };
}

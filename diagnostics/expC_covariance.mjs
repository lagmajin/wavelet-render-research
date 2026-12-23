// Verification for experiment C: why does the "estimated control" work?
// Claim: the block means m_b appear with opposite signs in mu_g_hat and in
// the residual mean, so their estimation error cancels:
//   Cov(mu_g_hat, residual) ~ -Var(mu_g_hat).
// This script measures the components across seeds.

import { mulberry32 } from "../src/rng.mjs";
import { FIELDS } from "../src/fields.mjs";
import { mean, variance } from "../src/metrics.mjs";

function covariance(a, b) {
  const ma = mean(a);
  const mb = mean(b);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - ma) * (b[i] - mb);
  return s / a.length;
}

export function runCCovariance({ N = 4096, N0 = 1024, seeds = 600, levels = [1, 2, 3, 4, 5], fieldName = "scene" } = {}) {
  const field = FIELDS[fieldName].fn;
  const muGs = Object.fromEntries(levels.map((l) => [l, []]));
  const ress = Object.fromEntries(levels.map((l) => [l, []]));
  const plains = [];

  for (let s = 0; s < seeds; s++) {
    const rng = mulberry32(9000 + s);
    const total = N0 + N;
    const vals = new Float64Array(total);
    const px = new Float64Array(total);
    const py = new Float64Array(total);
    for (let i = 0; i < total; i++) {
      px[i] = rng();
      py[i] = rng();
      vals[i] = field(px[i], py[i]);
    }
    plains.push(mean(vals));

    for (const level of levels) {
      const B = 1 << level;
      const bin = (i) => ((py[i] * B) | 0) * B + ((px[i] * B) | 0);
      const sums = new Float64Array(B * B);
      const counts = new Int32Array(B * B);
      for (let i = 0; i < N0; i++) {
        const bi = bin(i);
        sums[bi] += vals[i];
        counts[bi]++;
      }
      const overall = mean(vals.subarray(0, N0));
      const bm = new Float64Array(B * B);
      for (let i = 0; i < bm.length; i++) bm[i] = counts[i] ? sums[i] / counts[i] : overall;
      let muG = 0;
      for (let i = 0; i < bm.length; i++) muG += bm[i] / bm.length;
      let res = 0;
      for (let i = N0; i < total; i++) res += vals[i] - bm[bin(i)];
      res /= N;
      muGs[level].push(muG);
      ress[level].push(res);
    }
  }

  const varPlain = variance(plains);
  return levels.map((level) => {
    const vMu = variance(muGs[level]);
    const vRes = variance(ress[level]);
    const cov = covariance(muGs[level], ress[level]);
    const vTot = variance(muGs[level].map((v, i) => v + ress[level][i]));
    return { level, varPlain, vMu, vRes, cov, vTot, covOverMuG: cov / vMu, ratioToPlain: vTot / varPlain };
  });
}

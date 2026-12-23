// Experiment C -- multiresolution control variates.
//
// We want mu = integral f. A coarse piecewise-constant approximation g (Haar
// projection at level j) satisfies mu = mu_g + E[f - g].
//
// Two regimes are compared:
//
//  (1) exact control: g and mu_g are known (a cached coarse frame, an analytic
//      approximation, ...). Then Var = (1 - rho^2) Var(f)/N with
//      rho^2 = Var(g)/Var(f).
//
//  (2) estimated control: block means m_b are estimated from N0 samples and
//      mu_g_hat = mean(m_b). The estimator mu_g_hat + mean_N(f - g_hat) is
//      unbiased. Although mu_g_hat costs samples, it is negatively correlated
//      with the residual (the same m_b enters with opposite signs), so the
//      plug-in control variate still reduces variance. This experiment
//      measures by how much.

import { mulberry32 } from "../src/rng.mjs";
import { FIELDS } from "../src/fields.mjs";
import { mean, variance } from "../src/metrics.mjs";

const DENSE = 512;

function denseStats(field, levels) {
  const vals = new Float64Array(DENSE * DENSE);
  for (let r = 0; r < DENSE; r++) {
    for (let c = 0; c < DENSE; c++) vals[r * DENSE + c] = field((c + 0.5) / DENSE, (r + 0.5) / DENSE);
  }
  const vf = variance(vals);
  const out = {};
  for (const level of levels) {
    const B = 1 << level;
    const bs = DENSE / B;
    const blockMean = new Float64Array(B * B);
    let muG = 0;
    for (let br = 0; br < B; br++) {
      for (let bc = 0; bc < B; bc++) {
        let s = 0;
        for (let r = 0; r < bs; r++) {
          for (let c = 0; c < bs; c++) s += vals[(br * bs + r) * DENSE + bc * bs + c];
        }
        const m = s / (bs * bs);
        blockMean[br * B + bc] = m;
        muG += m / (B * B);
      }
    }
    let vg = 0;
    for (let i = 0; i < blockMean.length; i++) vg += (blockMean[i] - muG) ** 2;
    vg /= blockMean.length;
    out[level] = { rho2: vg / vf, muG, blockMean, B };
  }
  return out;
}

export function runExpC({ N = 4096, N0 = 1024, seeds = 300, levels = [1, 2, 3, 4, 5], fieldName = "scene" } = {}) {
  const field = FIELDS[fieldName].fn;
  const dense = denseStats(field, levels);
  const plain = [];
  const cvExact = Object.fromEntries(levels.map((l) => [l, []]));
  const cvEstimated = Object.fromEntries(levels.map((l) => [l, []]));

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
    plain.push(mean(vals));

    for (const level of levels) {
      const B = 1 << level;
      const bin = (i) => ((py[i] * B) | 0) * B + ((px[i] * B) | 0);

      // (1) exact control: g and mu_g known; residual over the last N samples.
      const { muG, blockMean } = dense[level];
      let resExact = 0;
      for (let i = N0; i < total; i++) resExact += vals[i] - blockMean[bin(i)];
      cvExact[level].push(muG + resExact / N);

      // (2) estimated control: block means from the first N0 samples.
      const sums0 = new Float64Array(B * B);
      const counts0 = new Int32Array(B * B);
      for (let i = 0; i < N0; i++) {
        const bi = bin(i);
        sums0[bi] += vals[i];
        counts0[bi]++;
      }
      const overall0 = mean(vals.subarray(0, N0));
      const bm0 = new Float64Array(B * B);
      for (let i = 0; i < bm0.length; i++) bm0[i] = counts0[i] ? sums0[i] / counts0[i] : overall0;
      let muGHat = 0;
      for (let i = 0; i < bm0.length; i++) muGHat += bm0[i] / bm0.length;
      let resPaid = 0;
      for (let i = N0; i < total; i++) resPaid += vals[i] - bm0[bin(i)];
      cvEstimated[level].push(muGHat + resPaid / N);
    }
  }

  const varPlain = variance(plain);
  const varRatioExact = {};
  const varRatioEstimated = {};
  for (const l of levels) {
    varRatioExact[l] = variance(cvExact[l]) / varPlain;
    varRatioEstimated[l] = variance(cvEstimated[l]) / varPlain;
  }

  return {
    field: fieldName,
    N,
    N0,
    seeds,
    levels,
    varPlain,
    varRatioExact,
    varRatioEstimated,
    rho2Exact: Object.fromEntries(levels.map((l) => [l, dense[l].rho2])),
  };
}

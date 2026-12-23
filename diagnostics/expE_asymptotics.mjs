// Verification for experiment E's D4 exponent.
//
// First hypothesis (wrong): the 3.14 instead of 4 was due to a short
// asymptotic range. Growing N does not move the estimate towards 4, so the
// real cause is the field not being smooth on the torus: a Gaussian centred
// at 0.5 has a derivative kink where it wraps around the periodic boundary.
// Truly periodic smooth fields (a sinusoid, a von Mises bump) recover e = 4
// for D4 exactly. This script documents both effects.

import { HAAR, D4, dwt2 } from "../src/wavelets.mjs";
import { logYSlope } from "../src/metrics.mjs";

const gauss = (x, y) => Math.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.3 * 0.3));
const gaussTor = (x, y) =>
  Math.exp(-(Math.sin(Math.PI * (x - 0.5)) ** 2 + Math.sin(Math.PI * (y - 0.5)) ** 2) / (2 * 0.1 * 0.1));
const sinusoid = (x, y) => 1 + 0.5 * Math.sin(2 * Math.PI * x) * Math.cos(2 * Math.PI * y);

function energyProfile(field, N, levels) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);
  return [HAAR, D4].map((bank) => {
    const coefs = dwt2(img, N, levels, bank.h);
    const E = [];
    for (let lev = 0; lev < levels; lev++) {
      const M = N >> lev;
      const half = M >> 1;
      let e = 0;
      for (let r = half; r < M; r++) for (let c = 0; c < half; c++) e += coefs[r * N + c] ** 2;
      for (let r = 0; r < half; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      for (let r = half; r < M; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      E.push(e);
    }
    return { bank: bank.name, E };
  });
}

export function runEAsymptotics() {
  const rows = [];
  const N = 1024;
  const levels = Math.log2(N);
  for (const [name, field] of Object.entries({ gauss, gaussTor, sinusoid })) {
    for (const { bank, E } of energyProfile(field, N, levels)) {
      const xs = [];
      const ys = [];
      for (let lev = 1; lev <= 4; lev++) {
        xs.push(lev);
        ys.push(E[lev]);
      }
      rows.push({ field: name, bank, N, range: [1, 4], exponent: logYSlope(xs, ys) / Math.log10(2) });
    }
  }
  return rows;
}

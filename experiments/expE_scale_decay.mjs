// Experiment E -- energy decay across wavelet scales.
//
// For the detail energy at level lev (support ~ 2^{lev+1} pixels), the
// coefficient-counting argument in docs/theory.md predicts
//
//   E_lev ~ 2^{e * lev},   e = 2p  for a smooth field  (Haar: 2, D4: 4)
//                          e = 1   for an edge-dominated field
//
// because energy concentrates at coarse scales for smooth fields while edge
// coefficients grow only like 2^{lev/2} each in number times magnitude.
// This experiment measures e with a log10(E) vs lev regression.
//
// Two purpose-built analysis fields (a smooth field that is truly smooth on
// the torus, and a wavy half-plane edge) make the asymptotic regime long
// enough to check the prediction; the three radiance fields show how real
// mixed content deviates.

import { HAAR, D4, dwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { logYSlope } from "../src/metrics.mjs";

const TAU = 2 * Math.PI;

const ANALYSIS_FIELDS = [
  // Periodic bump: smooth across the torus boundary.
  [
    "smoothPeriodic",
    (x, y) => Math.exp(-(Math.sin(Math.PI * (x - 0.5)) ** 2 + Math.sin(Math.PI * (y - 0.5)) ** 2) / (2 * 0.1 * 0.1)),
  ],
  ["planeEdge", (x, y) => (y > 0.5 + 0.08 * Math.sin(TAU * x) ? 1 : 0)],
];

export function runExpE({ N = 1024, levels = 10, fitFrom = 1, fitTo = 4 } = {}) {
  const entries = [
    ...Object.entries(FIELDS).map(([name, f]) => [name, f.fn]),
    ...ANALYSIS_FIELDS,
  ];
  const rows = [];
  for (const [fname, field] of entries) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) img[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);
    }
    for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const energies = [];
      for (let lev = 0; lev < levels; lev++) {
        const M = N >> lev;
        const half = M >> 1;
        let e = 0;
        for (let r = half; r < M; r++) for (let c = 0; c < half; c++) e += coefs[r * N + c] ** 2;
        for (let r = 0; r < half; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
        for (let r = half; r < M; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
        energies.push(e);
      }
      const xs = [];
      const ys = [];
      for (let lev = fitFrom; lev <= fitTo; lev++) {
        xs.push(lev);
        ys.push(energies[lev]);
      }
      const exponent = logYSlope(xs, ys) / Math.log10(2);
      rows.push({ field: fname, bank: bankName, energies, exponent, fit: [fitFrom, fitTo] });
    }
  }
  return { N, levels, fit: [fitFrom, fitTo], rows };
}

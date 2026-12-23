// Experiment A -- nonlinear approximation.
//
// Question: how fast does the L2 error of a best-M-term wavelet approximation
// decay for radiance-like images? Theory predicts ||f - f_M||_2 <= C M^{-s/d}
// for f in the Besov space B^s_2,infty with d = 2. The slope of the log-log
// error curve is therefore -s/2, and a larger s (smoother field, higher-order
// wavelet) means faster decay.

import { HAAR, D4, dwt2, idwt2, rankDetails, composeKept, l2sq } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { logLogSlope } from "../src/metrics.mjs";

export const KEEP_LIST = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

export function runExpA({ N = 256, levels = 6 } = {}) {
  const banks = [HAAR, D4];
  const rows = [];
  const grid = new Float64Array(N * N);
  for (const [fname, field] of Object.entries(FIELDS)) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) grid[r * N + c] = field.fn((c + 0.5) / N, (r + 0.5) / N);
    }
    const energy = l2sq(grid);
    for (const bank of banks) {
      const coefs = dwt2(grid, N, levels, bank.h);
      const ranked = rankDetails(coefs, N, levels);
      for (const keep of KEEP_LIST) {
        const rec = idwt2(composeKept(coefs, N, levels, ranked, keep), N, levels, bank.h);
        let err2 = 0;
        for (let i = 0; i < grid.length; i++) {
          const d = grid[i] - rec[i];
          err2 += d * d;
        }
        rows.push({ field: fname, bank: bank.name, keep, relError: Math.sqrt(err2 / energy) });
      }
    }
  }

  // Fitted decay exponent -s/2 on the middle range.
  const slopes = {};
  for (const fname of Object.keys(FIELDS)) {
    for (const bank of banks) {
      const pts = rows.filter(
        (r) => r.field === fname && r.bank === bank.name && r.keep >= 64 && r.keep <= 8192,
      );
      slopes[`${fname}/${bank.name}`] = logLogSlope(
        pts.map((p) => p.keep),
        pts.map((p) => p.relError),
      );
    }
  }

  return { N, levels, keepList: KEEP_LIST, rows, slopes };
}

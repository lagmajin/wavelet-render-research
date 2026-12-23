// Verification for experiment A: why is the checkerboard represented exactly
// by Haar already at M=16384? Count the nonzero detail coefficients. If the
// count matches the M at which the relative error collapses, the explanation
// is simply "all significant coefficients were kept".

import { HAAR, D4, dwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

export function runCheckerSparsity({ N = 256, levels = 6, threshold = 1e-12 } = {}) {
  const field = FIELDS.checker.fn;
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) img[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);
  }
  const K = N >> levels;
  return [HAAR, D4].map((bank) => {
    const coefs = dwt2(img, N, levels, bank.h);
    let nonzero = 0;
    let approxNonzero = 0;
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        if (Math.abs(coefs[r * N + c]) > threshold) {
          nonzero++;
          if (r < K && c < K) approxNonzero++;
        }
      }
    }
    return { bank: bank.name, nonzero, approxNonzero, details: nonzero - approxNonzero };
  });
}

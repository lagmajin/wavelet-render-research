// Experiment W -- wavelet packet best basis vs the standard multilevel basis.
//
// For a Lagrangian cost the best basis over the packet tree down to 2x2 leaves is chosen by
// a post-order DP: at each node either keep its own coefficients (cost
// sum min(c^2, tau)) or expand into its four children. Sweeping tau traces the
// rate-distortion curve, which is compared with plain M-term thresholding in
// the standard multilevel Haar basis at equal kept-coefficient counts.

import { HAAR, dwt2 } from "../src/wavelets.mjs";
import { sceneField, smoothField } from "../src/fields.mjs";

const N = 128;

function bestBasis(u, tau) {
  const n = Math.round(Math.sqrt(u.length));
  // Keep distortion separate to avoid cancellation in cost - tau * kept.
  let stopError2 = 0;
  let stopCost = 0;
  let stopKept = 0;
  for (const v of u) {
    const c2 = v * v;
    stopCost += Math.min(c2, tau);
    if (c2 > tau) stopKept++;
    else stopError2 += c2;
  }
  if (n <= 2) return { cost: stopCost, kept: stopKept, error2: stopError2 };
  const coef = dwt2(u, n, 1, HAAR.h);
  const half = n >> 1;
  let childError2 = 0;
  let childCost = 0;
  let childKept = 0;
  for (const [r0, c0] of [[0, 0], [0, half], [half, 0], [half, half]]) {
    const child = new Float64Array(half * half);
    for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) child[r * half + c] = coef[(r0 + r) * n + c0 + c];
    const res = bestBasis(child, tau);
    childCost += res.cost;
    childError2 += res.error2;
    childKept += res.kept;
  }
  return childCost <= stopCost ? { cost: childCost, kept: childKept, error2: childError2 } : { cost: stopCost, kept: stopKept, error2: stopError2 };
}

export function runExpW({ taus = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5] } = {}) {
  const rows = [];
  for (const [name, field] of [["scene", sceneField], ["smooth", smoothField]]) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);
    const std = dwt2(img, N, Math.log2(N), HAAR.h);
    const sorted = Array.from(std).map((v) => v * v).sort((a, b) => b - a);
    const suffix = new Float64Array(sorted.length + 1);
    for (let i = sorted.length - 1; i >= 0; i--) suffix[i] = suffix[i + 1] + sorted[i];
    for (const tau of taus) {
      const bb = bestBasis(img, tau);
      const e2 = suffix[Math.min(bb.kept, sorted.length)];
      rows.push({ field: name, tau, kept: bb.kept, bestBasisCost: bb.cost, bestBasisError2: bb.error2, standardError2: e2, gain: e2 / Math.max(bb.error2, 1e-30) });
    }
  }
  return { N, rows };
}
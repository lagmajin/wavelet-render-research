// Experiment U -- volumetric visibility with a multiresolution bound.
//
// Density field sigma(x,y,z) = sum of Gaussian blobs; transmittance along z is
// V(x,y) = exp(-tau(x,y)) with tau the optical depth. For a block of the image
// (a tile in x,y) a lower bound of tau over all rays is
//   tau_min = sum_z sigma_min(tile, z) dz,
// where sigma_min is a sum of per-blob minima (each blob's minimum over the box
// is attained at its farthest point). Hence V <= exp(-tau_min) on the block and
// shading can be skipped when exp(-tau_min) <= tau.
//
// Reported per tolerance: skipped area fraction, relative error of the skipped
// contribution, and the number of block evaluations (each costs N z-cells).

import { mulberry32 } from "../src/rng.mjs";

const BLOBS = [
  { x: 0.3, y: 0.35, z: 0.4, s: 0.12, amp: 6 },
  { x: 0.65, y: 0.55, z: 0.6, s: 0.1, amp: 7 },
  { x: 0.5, y: 0.75, z: 0.35, s: 0.14, amp: 5 },
];

const sigmaAt = (x, y, z) => {
  let v = 0;
  for (const b of BLOBS) v += b.amp * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2 + (z - b.z) ** 2) / (2 * b.s * b.s));
  return v;
};

// Lower bound of sigma over the box [x0,x1]x[y0,y1]x[z0,z1].
const sigmaMin = (x0, x1, y0, y1, z0, z1) => {
  let v = 0;
  for (const b of BLOBS) {
    // Minimum of the Gaussian over the box is at the farthest corner.
    const dx = Math.max(Math.abs(x0 - b.x), Math.abs(x1 - b.x));
    const dy = Math.max(Math.abs(y0 - b.y), Math.abs(y1 - b.y));
    const dz = Math.max(Math.abs(z0 - b.z), Math.abs(z1 - b.z));
    v += b.amp * Math.exp(-(dx * dx + dy * dy + dz * dz) / (2 * b.s * b.s));
  }
  return v;
};

export function runExpU({ N = 64, tolerances = [0, 0.1, 0.3, 0.5], maxDepth = 8, mode = "fixed" } = {}) {
  const dz = 1 / N;
  // Exact transmittance per pixel.
  const V = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      let tau = 0;
      for (let k = 0; k < N; k++) tau += sigmaAt((c + 0.5) / N, (r + 0.5) / N, (k + 0.5) / N) * dz;
      V[r * N + c] = Math.exp(-tau);
    }
  }
  let ref2 = 0;
  for (const v of V) ref2 += v * v;

  let sigmaEvals = 0;
  const tauMinAdaptive = (x0, x1, y0, y1) => {
    // Refine z only where the density is non-negligible; a smaller z-box has a
    // larger minimum, so refining tightens the tau lower bound.
    const rec = (z0, z1, depth) => {
      sigmaEvals++;
      const smin = sigmaMin(x0, x1, y0, y1, z0, z1);
      if (smin <= 1e-6 || depth >= maxDepth) return smin * (z1 - z0);
      const zm = 0.5 * (z0 + z1);
      return rec(z0, zm, depth + 1) + rec(zm, z1, depth + 1);
    };
    return rec(0, 1, 0);
  };
  const tauMinTile = (x0, x1, y0, y1) => {
    if (mode === "adaptive") return tauMinAdaptive(x0, x1, y0, y1);
    let tau = 0;
    for (let k = 0; k < N; k++) {
      sigmaEvals++;
      tau += sigmaMin(x0, x1, y0, y1, k / N, (k + 1) / N) * dz;
    }
    return tau;
  };

  const rows = [];
  for (const tau of tolerances) {
    const mask = new Uint8Array(N * N);
    let evals = 0;
    let skipped = 0;
    const walk = (ox, oy, size) => {
      evals++;
      const tauMin = tauMinTile(ox / N, (ox + size) / N, oy / N, (oy + size) / N);
      if (Math.exp(-tauMin) <= tau) {
        for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) mask[(oy + r) * N + ox + c] = 1;
        skipped += size * size;
        return;
      }
      if (size === 1) return;
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(ox + dc * half, oy + dr * half, half);
    };
    walk(0, 0, N);
    let err2 = 0;
    for (let i = 0; i < V.length; i++) if (mask[i]) err2 += V[i] * V[i];
    rows.push({ tau, mode, skippedFraction: skipped / (N * N), blockEvals: evals, sigmaEvals, relError: Math.sqrt(err2 / ref2) });
  }
  return { N, mode, rows };
}
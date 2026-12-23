// Experiment K -- Wavelet Visibility.
//
// Goal: skip expensive shading evaluations in regions that are provably
// occluded, using a multiresolution visibility mask (a quadtree whose leaves
// are "fully visible", "fully occluded" or "boundary"). The mask is the Haar
// significance structure of the visibility function V: a block is skipped
// when V vanishes on it at every finer scale.
//
// Measurements:
//   - visibility tests and shading evaluations vs brute force (one test and
//     one shading call per pixel),
//   - image error against the full evaluation,
//   - conservative geometric tests (box vs disk) must give exactly zero error,
//     a cheap center-sampling mask is not conservative and is measured too,
//   - nonzero Haar coefficients of V per level, showing that the mask cost is
//     driven by the 1D boundary (O(2^j) per level), not by the area.

import { HAAR, dwt2 } from "../src/wavelets.mjs";
import { sceneField } from "../src/fields.mjs";

const GRID = 128;
const PIXEL_LEVEL = 7;

const OCCLUDERS = [
  { cx: 0.35, cy: 0.4, r: 0.18 },
  { cx: 0.68, cy: 0.62, r: 0.14 },
  { cx: 0.5, cy: 0.15, r: 0.1 },
];

const occluded = (x, y) => OCCLUDERS.some((o) => Math.hypot(x - o.cx, y - o.cy) < o.r);
const shading = sceneField;

// Conservative classification of a pixel block against the disks.
function classifyBlock(ox, oy, size) {
  const x0 = ox / GRID;
  const x1 = (ox + size) / GRID;
  const y0 = oy / GRID;
  const y1 = (oy + size) / GRID;

  let intersects = false;
  for (const o of OCCLUDERS) {
    const nx = Math.max(x0 - o.cx, 0, o.cx - x1);
    const ny = Math.max(y0 - o.cy, 0, o.cy - y1);
    const nearest = Math.hypot(nx, ny);
    const farthest = Math.max(
      Math.hypot(x0 - o.cx, y0 - o.cy),
      Math.hypot(x1 - o.cx, y0 - o.cy),
      Math.hypot(x0 - o.cx, y1 - o.cy),
      Math.hypot(x1 - o.cx, y1 - o.cy),
    );
    if (farthest < o.r) return "inside";
    if (nearest <= o.r) intersects = true;
  }
  return intersects ? "boundary" : "outside";
}

function referenceImage() {
  const img = new Float64Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      const x = (c + 0.5) / GRID;
      const y = (r + 0.5) / GRID;
      img[r * GRID + c] = occluded(x, y) ? 0 : shading(x, y);
    }
  }
  return img;
}

function relError(img, ref) {
  let e = 0;
  let s = 0;
  for (let i = 0; i < img.length; i++) {
    e += (img[i] - ref[i]) ** 2;
    s += ref[i] ** 2;
  }
  return Math.sqrt(e / s);
}

export function runExpK() {
  const ref = referenceImage();

  // ---- conservative hierarchical mask ----
  const mask = new Float64Array(GRID * GRID); // 0 visible, 0.5 boundary, 1 skipped
  let vTestsCons = 0;
  let shadingCons = 0;
  const walkCons = (ox, oy, size) => {
    vTestsCons++;
    const cls = classifyBlock(ox, oy, size);
    if (cls === "inside") {
      for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) mask[(oy + r) * GRID + ox + c] = 1;
      return;
    }
    if (cls === "outside") return;
    if (size === 1) {
      mask[oy * GRID + ox] = 0.5;
      return;
    }
    const half = size / 2;
    for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walkCons(ox + dc * half, oy + dr * half, half);
  };
  walkCons(0, 0, GRID);
  // shading is needed for every pixel not skipped
  for (let i = 0; i < mask.length; i++) if (mask[i] !== 1) shadingCons++;
  const imgCons = Float64Array.from(ref, (v, i) => (mask[i] === 1 ? 0 : v));

  // ---- sampled masks (not conservative) ----
  const sampledMask = (pattern) => {
    let vTests = 0;
    const m = new Float64Array(GRID * GRID);
    const walk = (ox, oy, size) => {
      vTests++;
      const allOccluded = pattern.every(([u, v]) => occluded((ox + u * size) / GRID, (oy + v * size) / GRID));
      if (allOccluded) {
        for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) m[(oy + r) * GRID + ox + c] = 1;
        return;
      }
      if (size === 1) return;
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(ox + dc * half, oy + dr * half, half);
    };
    walk(0, 0, GRID);
    let shadingCount = 0;
    for (let i = 0; i < m.length; i++) if (m[i] !== 1) shadingCount++;
    const img = Float64Array.from(ref, (v, i) => (m[i] === 1 ? 0 : v));
    const skipped = m.reduce((a, v) => a + (v === 1 ? 1 : 0), 0);
    return { vTests, shadingCount, skipped, err: relError(img, ref) };
  };
  const center = sampledMask([[0.5, 0.5]]);
  const five = sampledMask([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]]);

  // ---- visibility wavelet profile ----
  const vImg = new Float64Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) vImg[r * GRID + c] = occluded((c + 0.5) / GRID, (r + 0.5) / GRID) ? 1 : 0;
  }
  const vCoefs = dwt2(vImg, GRID, PIXEL_LEVEL, HAAR.h);
  const levelNonzero = [];
  for (let lev = 0; lev < PIXEL_LEVEL; lev++) {
    const M = GRID >> lev;
    const half = M >> 1;
    let count = 0;
    const bump = (r, c) => {
      if (Math.abs(vCoefs[r * GRID + c]) > 1e-12) count++;
    };
    for (let r = half; r < M; r++) for (let c = 0; c < half; c++) bump(r, c);
    for (let r = 0; r < half; r++) for (let c = half; c < M; c++) bump(r, c);
    for (let r = half; r < M; r++) for (let c = half; c < M; c++) bump(r, c);
    levelNonzero.push(count);
  }

  const total = GRID * GRID;
  const skippedCons = mask.reduce((a, v) => a + (v === 1 ? 1 : 0), 0);

  return {
    grid: GRID,
    total,
    rows: [
      {
        method: "brute force",
        visibilityTests: total,
        shadingEvaluations: total,
        skippedFraction: 0,
        relError: 0,
      },
      {
        method: "hierarchical conservative",
        visibilityTests: vTestsCons,
        shadingEvaluations: shadingCons,
        skippedFraction: skippedCons / total,
        relError: relError(imgCons, ref),
      },
      {
        method: "hierarchical center-sample",
        visibilityTests: center.vTests,
        shadingEvaluations: center.shadingCount,
        skippedFraction: center.skipped / total,
        relError: center.err,
      },
      {
        method: "hierarchical 5-point sample",
        visibilityTests: five.vTests,
        shadingEvaluations: five.shadingCount,
        skippedFraction: five.skipped / total,
        relError: five.err,
      },
    ],
    levelNonzero,
    mask,
    occludedFraction: skippedCons / total,
  };
}

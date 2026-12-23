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

// Temporal visibility: a disk occluder moves across the receiver. The
// conservative mask of each frame is compared with an incremental update that
// re-tests only the previous frame's leaves and refines the ones whose status
// changed. Block tests per frame measure the saved work; the skipped area is
// identical because the classification is the same.
export function runExpKTime({ N = 128, frames = 8, vx = 0.01, vy = 0.006, radius = 0.18 } = {}) {
  const center = (t) => [0.35 + vx * t, 0.45 + vy * t];
  const classify = (ox, oy, size, c) => {
    const x0 = ox / N;
    const x1 = (ox + size) / N;
    const y0 = oy / N;
    const y1 = (oy + size) / N;
    const nx = Math.max(x0 - c[0], 0, c[0] - x1);
    const ny = Math.max(y0 - c[1], 0, c[1] - y1);
    const nearest = Math.hypot(nx, ny);
    const farthest = Math.max(
      Math.hypot(x0 - c[0], y0 - c[1]),
      Math.hypot(x1 - c[0], y0 - c[1]),
      Math.hypot(x0 - c[0], y1 - c[1]),
      Math.hypot(x1 - c[0], y1 - c[1]),
    );
    if (farthest < radius) return "inside";
    if (nearest > radius) return "outside";
    return "boundary";
  };

  const rows = [];
  let prevLeaves = null;
  for (let t = 0; t < frames; t++) {
    const c = center(t);
    let fullTests = 0;
    let fullSkipped = 0;
    const fullLeaves = [];
    const walk = (ox, oy, size) => {
      fullTests++;
      const cls = classify(ox, oy, size, c);
      if (cls === "inside") {
        fullSkipped += size * size;
        fullLeaves.push({ ox, oy, size, status: "inside" });
        return;
      }
      if (cls === "outside") {
        fullLeaves.push({ ox, oy, size, status: "outside" });
        return;
      }
      if (size === 1) {
        fullLeaves.push({ ox, oy, size, status: "boundary" });
        return;
      }
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(ox + dc * half, oy + dr * half, half);
    };
    walk(0, 0, N);

    let incrTests = 0;
    let changed = 0;
    const leaves = [];
    if (!prevLeaves) {
      incrTests = fullTests;
      leaves.push(...fullLeaves);
    } else {
      for (const lf of prevLeaves) {
        incrTests++;
        const cls = classify(lf.ox, lf.oy, lf.size, c);
        if ((lf.status === "inside" && cls === "inside") || (lf.status === "outside" && cls === "outside") || (lf.status === "boundary" && lf.size === 1)) {
          leaves.push({ ...lf, status: lf.status === "boundary" ? "boundary" : cls });
          continue;
        }
        changed++;
        const walk2 = (ox, oy, size) => {
          incrTests++;
          const cl = classify(ox, oy, size, c);
          if (cl === "inside") {
            leaves.push({ ox, oy, size, status: "inside" });
            return;
          }
          if (cl === "outside") {
            leaves.push({ ox, oy, size, status: "outside" });
            return;
          }
          if (size === 1) {
            leaves.push({ ox, oy, size: 1, status: "boundary" });
            return;
          }
          const half = size / 2;
          for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk2(ox + dc * half, oy + dr * half, half);
        };
        walk2(lf.ox, lf.oy, lf.size);
      }
    }
    // Regression check: every leaf is classified again from scratch and
    // compared with the reused status. Only "inside" (skipped) leaves that are
    // no longer inside are harmful.
    let mismatches = 0;
    let harmful = 0;
    for (const lf of leaves) {
      const cls = classify(lf.ox, lf.oy, lf.size, c);
      if (lf.status !== cls) mismatches++;
      if (lf.status === "inside" && cls !== "inside") harmful++;
    }
    rows.push({
      frame: t,
      fullTests,
      incrementalTests: incrTests,
      skippedFraction: fullSkipped / (N * N),
      changedLeaves: changed,
      leaves: leaves.length,
      mismatches,
      harmful,
    });
    prevLeaves = leaves;
  }
  return { N, frames, rows };
}

// How close is the full traversal to the unavoidable work? Every correct
// hierarchical mask must inspect the blocks that intersect the occluder
// boundary and their ancestors. This measures that minimal node set against
// the tests actually performed, which bounds what a motion-predicted scheme
// could ever save.
export function runExpKTimeBound({ N = 128, frames = 4, vx = 0.01, vy = 0.006, radius = 0.18 } = {}) {
  const center = (t) => [0.35 + vx * t, 0.45 + vy * t];
  const classify = (ox, oy, size, c) => {
    const x0 = ox / N;
    const x1 = (ox + size) / N;
    const y0 = oy / N;
    const y1 = (oy + size) / N;
    const nearest = Math.hypot(Math.max(x0 - c[0], 0, c[0] - x1), Math.max(y0 - c[1], 0, c[1] - y1));
    const farthest = Math.max(
      Math.hypot(x0 - c[0], y0 - c[1]),
      Math.hypot(x1 - c[0], y0 - c[1]),
      Math.hypot(x0 - c[0], y1 - c[1]),
      Math.hypot(x1 - c[0], y1 - c[1]),
    );
    if (farthest < radius) return "inside";
    if (nearest > radius) return "outside";
    return "boundary";
  };
  const rows = [];
  for (let t = 0; t < frames; t++) {
    const c = center(t);
    let tests = 0;
    const boundary = [];
    const walk = (l, r, cc) => {
      tests++;
      const size = N >> l;
      const cls = classify(cc * size, r * size, size, c);
      if (cls === "inside" || cls === "outside") return;
      if (size === 1) {
        boundary.push([l, r, cc]);
        return;
      }
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(l + 1, 2 * r + dr, 2 * cc + dc);
    };
    walk(0, 0, 0);
    const minimal = new Set();
    for (const [l, r, cc] of boundary) {
      let ll = l;
      let rr = r;
      let ccc = cc;
      while (ll >= 0) {
        minimal.add(`${ll}:${rr}:${ccc}`);
        rr >>= 1;
        ccc >>= 1;
        ll--;
      }
    }
    rows.push({ frame: t, fullTests: tests, boundaryPixels: boundary.length, minimalNodes: minimal.size, overhead: tests / minimal.size });
  }
  return { N, frames, rows };
}

// Motion-predicted visibility mask. Each leaf stores how far it is from the
// disk boundary (margin). At the next frame the occluder has moved by delta,
// so a leaf with margin > delta keeps its status without any geometry
// evaluation (triangle inequality); leaves within the swept band are
// re-classified and refined. Both node visits and geometry evaluations are
// counted, against the full traversal.
export function runExpKTimeMargin({ N = 128, frames = 8, vx = 0.01, vy = 0.006, radius = 0.18, rebuildEvery = Infinity } = {}) {
  const center = (t) => [0.35 + vx * t, 0.45 + vy * t];
  const delta = Math.hypot(vx, vy);
  const geo = (ox, oy, size, c) => {
    const x0 = ox / N;
    const x1 = (ox + size) / N;
    const y0 = oy / N;
    const y1 = (oy + size) / N;
    const nearest = Math.hypot(Math.max(x0 - c[0], 0, c[0] - x1), Math.max(y0 - c[1], 0, c[1] - y1));
    const farthest = Math.max(
      Math.hypot(x0 - c[0], y0 - c[1]),
      Math.hypot(x1 - c[0], y0 - c[1]),
      Math.hypot(x0 - c[0], y1 - c[1]),
      Math.hypot(x1 - c[0], y1 - c[1]),
    );
    if (farthest < radius) return { status: "inside", margin: radius - farthest };
    if (nearest > radius) return { status: "outside", margin: nearest - radius };
    return { status: "boundary", margin: -1 };
  };

  const rows = [];
  let prevLeaves = null;
  for (let t = 0; t < frames; t++) {
    const c = center(t);
    let fullTests = 0;
    const walkFull = (ox, oy, size) => {
      fullTests++;
      const { status } = geo(ox, oy, size, c);
      if (status !== "boundary" || size === 1) return;
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walkFull(ox + dc * half, oy + dr * half, half);
    };
    walkFull(0, 0, N);

    let visits = 0;
    let geometry = 0;
    const leaves = [];
    const refine = (ox, oy, size) => {
      geometry++;
      const { status, margin } = geo(ox, oy, size, c);
      if (status !== "boundary") {
        leaves.push({ ox, oy, size, status, margin });
        return;
      }
      if (size === 1) {
        leaves.push({ ox, oy, size: 1, status: "boundary", margin: -1 });
        return;
      }
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) refine(ox + dc * half, oy + dr * half, half);
    };
    if (!prevLeaves || t % rebuildEvery === 0) {
      // Periodic rebuild resets the accumulated leaf fragmentation.
      refine(0, 0, N);
    } else {
      for (const lf of prevLeaves) {
        visits++;
        if (lf.status !== "boundary" && lf.margin > delta) {
          // The occluder moved by delta since the margin was computed, so the
          // remaining margin is at least margin - delta (triangle inequality).
          // Reusing the stale margin would skip leaves the boundary crossed.
          leaves.push({ ...lf, margin: lf.margin - delta });
          continue;
        }
        refine(lf.ox, lf.oy, lf.size);
      }
    }
    // Regression check: re-classify every leaf from scratch. Only "inside"
    // (skipped) leaves that are no longer inside are harmful.
    let mismatches = 0;
    let harmful = 0;
    for (const lf of leaves) {
      const cls = geo(lf.ox, lf.oy, lf.size, c).status;
      if (lf.status !== cls) mismatches++;
      if (lf.status === "inside" && cls !== "inside") harmful++;
    }
    rows.push({ frame: t, fullTests, visits, geometry, leaves: leaves.length, mismatches, harmful });
    prevLeaves = leaves;
  }
  return { N, frames, delta, rows };
}

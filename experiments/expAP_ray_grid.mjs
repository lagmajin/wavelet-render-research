// Experiment AP -- ray-tracing acceleration structure: brute force vs a
// uniform spatial grid for nearest ray-box intersection.
//
// Core ray-tracing cost is ray-primitive intersection; production renderers
// use BVH/kd-tree/grid spatial indexes so a ray tests only nearby primitives.
// This is a self-contained deterministic 2D proof-of-concept of the same
// principle (the slab ray-AABB test and grid traversal generalize directly to
// 3D): N small axis-aligned boxes in [0,1]^2, M rays from a fixed origin.
// Brute force tests every box (oracle). A uniform grid registers each box in
// the cells its AABB overlaps and a 2D DDA walks only intersected cells,
// testing each box at most once per ray (stamp de-dup) with early exit.
// Correctness is checked by exact nearest-t agreement with brute force before
// any performance number is trusted. Read-only, no file writes.
//
// Reproduce:
//   node experiments/expAP_ray_grid.mjs
// Captured output: results/ray_grid.txt

import { mulberry32 } from "../src/rng.mjs";

const ORIGIN = { x: 0.5, y: 0.5 };

function makeBoxes(N, seed) {
  const rng = mulberry32(seed);
  const boxes = [];
  let guard = 0;
  while (boxes.length < N && guard < N * 40) {
    guard++;
    const cx = 0.04 + rng() * 0.92;
    const cy = 0.04 + rng() * 0.92;
    // Keep the ray origin outside every box.
    if ((cx - ORIGIN.x) ** 2 + (cy - ORIGIN.y) ** 2 < 0.18 ** 2) continue;
    const s = 0.006 + rng() * 0.010;
    boxes.push({ x0: cx - s / 2, y0: cy - s / 2, x1: cx + s / 2, y1: cy + s / 2 });
  }
  return boxes;
}

// 2D slab ray vs axis-aligned box. Returns entry t (>0 for origin outside),
// or Infinity on miss.
function rayBox(ox, oy, dx, dy, b) {
  let tmin = -Infinity;
  let tmax = Infinity;
  if (Math.abs(dx) < 1e-12) {
    if (ox < b.x0 || ox > b.x1) return Infinity;
  } else {
    let t1 = (b.x0 - ox) / dx;
    let t2 = (b.x1 - ox) / dx;
    if (t1 > t2) { const q = t1; t1 = t2; t2 = q; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return Infinity;
  }
  if (Math.abs(dy) < 1e-12) {
    if (oy < b.y0 || oy > b.y1) return Infinity;
  } else {
    let t1 = (b.y0 - oy) / dy;
    let t2 = (b.y1 - oy) / dy;
    if (t1 > t2) { const q = t1; t1 = t2; t2 = q; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return Infinity;
  }
  if (tmax < 0) return Infinity;
  return tmin >= 0 ? tmin : 0;
}

function bruteNearest(ox, oy, dx, dy, boxes) {
  let best = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const t = rayBox(ox, oy, dx, dy, boxes[i]);
    if (t < best) best = t;
  }
  return best;
}

function buildGrid(boxes, G) {
  const cell = 1 / G;
  const cells = Array.from({ length: G * G }, () => []);
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    let cx0 = Math.floor(b.x0 * G), cx1 = Math.floor(b.x1 * G);
    let cy0 = Math.floor(b.y0 * G), cy1 = Math.floor(b.y1 * G);
    cx0 = Math.max(0, Math.min(G - 1, cx0)); cx1 = Math.max(0, Math.min(G - 1, cx1));
    cy0 = Math.max(0, Math.min(G - 1, cy0)); cy1 = Math.max(0, Math.min(G - 1, cy1));
    for (let cy = cy0; cy <= cy1; cy++)
      for (let cx = cx0; cx <= cx1; cx++)
        cells[cy * G + cx].push(i);
  }
  return { cells, cell, G };
}

// Standard 2D Amanatides-Woo DDA with per-ray box de-dup and early exit.
function gridNearest(ox, oy, dx, dy, grid, boxes, stamp, mark) {
  const { cells, cell, G } = grid;
  let cx = Math.max(0, Math.min(G - 1, Math.floor(ox / cell)));
  let cy = Math.max(0, Math.min(G - 1, Math.floor(oy / cell)));
  const sx = dx > 0 ? 1 : -1;
  const sy = dy > 0 ? 1 : -1;
  let tx = Math.abs(dx) < 1e-12 ? Infinity
    : (dx > 0 ? ((cx + 1) * cell - ox) / dx : (cx * cell - ox) / dx);
  let ty = Math.abs(dy) < 1e-12 ? Infinity
    : (dy > 0 ? ((cy + 1) * cell - oy) / dy : (cy * cell - oy) / dy);
  const dtx = Math.abs(dx) < 1e-12 ? Infinity : cell / Math.abs(dx);
  const dty = Math.abs(dy) < 1e-12 ? Infinity : cell / Math.abs(dy);

  let best = Infinity;
  let tests = 0;
  let steps = 0;
  const maxSteps = 4 * G + 16;
  while (cx >= 0 && cx < G && cy >= 0 && cy < G && steps++ < maxSteps) {
    const list = cells[cy * G + cx];
    for (let k = 0; k < list.length; k++) {
      const id = list[k];
      if (stamp[id] === mark) continue;
      stamp[id] = mark;
      tests++;
      const t = rayBox(ox, oy, dx, dy, boxes[id]);
      if (t < best) best = t;
    }
    // Distance to next crossed cell boundary; stop if no later cell can beat best.
    if (tx < ty) {
      if (tx > best) break;
      cx += sx;
      tx += dtx;
    } else {
      if (ty > best) break;
      cy += sy;
      ty += dty;
    }
  }
  return { t: best, tests };
}

function timeMs(fn) {
  const t0 = performance.now();
  const r = fn();
  return { ms: performance.now() - t0, r };
}

export function runExpAP({ N = 4000, R = 4000, GS = [16, 32, 64, 128], seed = 20261230 } = {}) {
  const boxes = makeBoxes(N, seed);
  const rays = [];
  for (let j = 0; j < R; j++) {
    const a = (2 * Math.PI * j) / R;
    rays.push({ dx: Math.cos(a), dy: Math.sin(a) });
  }

  // Oracle: brute force nearest t per ray.
  const brute = timeMs(() => {
    const out = new Float64Array(R);
    for (let j = 0; j < R; j++) {
      const d = rays[j];
      out[j] = bruteNearest(ORIGIN.x, ORIGIN.y, d.dx, d.dy, boxes);
    }
    return out;
  });
  const bruteT = brute.r;

  const grids = [];
  for (const G of GS) {
    const built = timeMs(() => buildGrid(boxes, G));
    const grid = built.r;
    const stamp = new Int32Array(N);
    const q = timeMs(() => {
      let totalTests = 0;
      let mismatch = 0;
      for (let j = 0; j < R; j++) {
        const d = rays[j];
        const mark = j + 1;
        const res = gridNearest(ORIGIN.x, ORIGIN.y, d.dx, d.dy, grid, boxes, stamp, mark);
        totalTests += res.tests;
        const bt = bruteT[j];
        const gHit = Number.isFinite(res.t);
        const bHit = Number.isFinite(bt);
        if (gHit !== bHit) mismatch++;
        else if (gHit) {
          const rel = Math.abs(res.t - bt) / Math.max(1e-9, Math.abs(bt));
          if (rel > 1e-7) mismatch++;
        }
      }
      return { totalTests, mismatch };
    });
    grids.push({
      G,
      buildMs: built.ms,
      queryMs: q.ms,
      totalTests: q.r.totalTests,
      avgTests: q.r.totalTests / R,
      mismatch: q.r.mismatch,
      speedup: brute.ms / q.ms,
    });
  }

  return {
    N, R, origin: ORIGIN,
    brute: { ms: brute.ms, testsPerRay: N, totalTests: N * R },
    grids,
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAP();
  console.log("$ node experiments/expAP_ray_grid.mjs   (deterministic 2D ray-box brute vs uniform grid)");
  console.log(`# ${r.N} small axis-aligned boxes in [0,1]^2, ${r.R} rays from origin (${r.origin.x},${r.origin.y}); nearest ray-box t.`);
  console.log(`# Brute force: ${r.brute.testsPerRay} tests/ray = ${r.brute.totalTests} total, ${r.brute.ms.toFixed(1)} ms.`);
  console.log("G build_ms query_ms avg_tests/ray total_tests mismatch speedup_x");
  for (const g of r.grids) {
    console.log(`G=${g.G} build=${g.buildMs.toFixed(1)} query=${g.queryMs.toFixed(1)} avgTests=${g.avgTests.toFixed(1)} totalTests=${g.totalTests} mismatch=${g.mismatch} speedup=${g.speedup.toFixed(2)}`);
  }
  console.log("# expAP done. mismatch must be 0 (grid nearest t agrees with brute force). Uniform grid cuts candidate tests; resolution trades coarse-cell density vs empty-cell traversal. Production ray tracers use BVH/kd-tree; the slab test and spatial-index principle generalize to 3D.");
}

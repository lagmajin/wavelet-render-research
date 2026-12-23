// Experiment V -- specular reprojection residual, first stage (Issue #11).
//
// Minimal 3D scene with a mirror sphere, an emissive sphere and a checker wall,
// rendered by ray casting with one reflection bounce. The camera translates by
// (dx, dy) between two frames under an orthographic projection, so the direct
// image shifts rigidly while the reflected image inside the mirror moves with a
// different, distorted apparent motion. The reprojection residual
// frame2 - shift(frame1) is Haar-decomposed and the per-band energies are
// recorded: the sphere rim, the emissive image and the new exposure all live in
// specific bands.

import { HAAR, dwt2 } from "../src/wavelets.mjs";

const N = 128;
const LEVELS = 6;
const MIRROR = { c: [0.5, 0.5, 0.0], r: 0.22 };
const EMIT = { c: [0.35, 0.62, -0.35], r: 0.07 };
const WALL_Z = -1.5;

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

function hitSphere(o, d, s) {
  const oc = sub(o, s.c);
  const b = dot(oc, d);
  const c = dot(oc, oc) - s.r * s.r;
  const disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  return t > 1e-6 ? t : null;
}

const checker = (x, y) => ((Math.floor(x * 10) + Math.floor(y * 10)) & 1 ? 0.9 : 0.2);

function shade(o, d, depth = 0) {
  let best = null;
  const tm = hitSphere(o, d, MIRROR);
  if (tm !== null) best = { t: tm, kind: "mirror" };
  const te = hitSphere(o, d, EMIT);
  if (te !== null && (best === null || te < best.t)) best = { t: te, kind: "emit" };
  if (d[2] < -1e-9) {
    const tw = (WALL_Z - o[2]) / d[2];
    if (tw > 1e-6 && (best === null || tw < best.t)) best = { t: tw, kind: "wall" };
  }
  if (!best) return 0.05;
  const p = [o[0] + best.t * d[0], o[1] + best.t * d[1], o[2] + best.t * d[2]];
  if (best.kind === "emit") return 1.0;
  if (best.kind === "wall") return checker(p[0], p[1]);
  if (depth >= 1) return 0.02;
  const n = [(p[0] - MIRROR.c[0]) / MIRROR.r, (p[1] - MIRROR.c[1]) / MIRROR.r, (p[2] - MIRROR.c[2]) / MIRROR.r];
  const dn = dot(d, n);
  const refl = [d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1], d[2] - 2 * dn * n[2]];
  return shade(p, refl, depth + 1);
}

function render(cx, cy) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N - 0.5 + cx;
      const y = (r + 0.5) / N - 0.5 + cy;
      img[r * N + c] = shade([x, y, -1], [0, 0, 1], 0);
    }
  }
  return img;
}

// Bilinear shift by (sx, sy) pixels.
function shiftImage(img, sx, sy) {
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    const fy = r - sy;
    const y0 = Math.floor(fy);
    const ty = fy - y0;
    for (let c = 0; c < N; c++) {
      const fx = c - sx;
      const x0 = Math.floor(fx);
      const tx = fx - x0;
      const g = (yy, xx) => img[(((yy % N) + N) % N) * N + (((xx % N) + N) % N)];
      out[r * N + c] =
        (1 - tx) * (1 - ty) * g(y0, x0) +
        tx * (1 - ty) * g(y0, x0 + 1) +
        (1 - tx) * ty * g(y0 + 1, x0) +
        tx * ty * g(y0 + 1, x0 + 1);
    }
  }
  return out;
}

export function runExpV({ dx = 0.01, dy = 0.006 } = {}) {
  const f1 = render(0, 0);
  const f2 = render(dx, dy);
  // Orthographic camera translation shifts the image by -(dx, dy) in domain
  // units, i.e. -dx*N pixels.
  const warped = shiftImage(f1, -dx * N, -dy * N);
  const residual = Float64Array.from(f2, (v, i) => v - warped[i]);

  const coefs = dwt2(residual, N, LEVELS, HAAR.h);
  const bandEnergy = [];
  for (let lev = 0; lev < LEVELS; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    let e = 0;
    for (let r = half; r < M; r++) for (let c = 0; c < half; c++) e += coefs[r * N + c] ** 2;
    for (let r = 0; r < half; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
    for (let r = half; r < M; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
    bandEnergy.push(e);
  }
  let residualEnergy = 0;
  for (const v of residual) residualEnergy += v * v;
  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  return {
    dx,
    dy,
    residualEnergy,
    frameEnergy,
    relativeResidual: Math.sqrt(residualEnergy / frameEnergy),
    bandEnergy,
    bandFraction: bandEnergy.map((e) => e / Math.max(residualEnergy, 1e-30)),
  };
}
// Stage 2 (Issue #11): compare the surface-motion reprojection (global camera
// shift) with a reflection-aware one. The latter uses the oracle block-matching
// flow between the two rendered frames (the "all traced" solution) and forces
// an update on blocks whose best match error is above a threshold (new
// exposure). Per-band Haar energies are recorded for both residuals.
export function runExpVStage2({ dx = 0.01, dy = 0.006, blockSize = 8, search = 6, threshold = 0.02 } = {}) {
  const f1 = render(0, 0);
  const f2 = render(dx, dy);

  const warpGlobal = shiftImage(f1, -dx * N, -dy * N);

  const B = N / blockSize;
  const warpFlow = new Float64Array(N * N);
  const flow = [];
  let forcedBlocks = 0;
  for (let by = 0; by < B; by++) {
    for (let bx = 0; bx < B; bx++) {
      let best = { err: Infinity, sx: 0, sy: 0 };
      for (let sy = -search; sy <= search; sy++) {
        for (let sx = -search; sx <= search; sx++) {
          let err = 0;
          for (let r = 0; r < blockSize; r++) {
            for (let c = 0; c < blockSize; c++) {
              const y = by * blockSize + r;
              const x = bx * blockSize + c;
              const v = f1[((y - sy + N) % N) * N + ((x - sx + N) % N)];
              err += (f2[y * N + x] - v) ** 2;
            }
          }
          if (err < best.err) best = { err, sx, sy };
        }
      }
      const forced = best.err / (blockSize * blockSize) > threshold;
      if (forced) forcedBlocks++;
      flow.push({ bx, by, sx: best.sx, sy: best.sy, err: best.err / (blockSize * blockSize), forced });
      for (let r = 0; r < blockSize; r++) {
        for (let c = 0; c < blockSize; c++) {
          const y = by * blockSize + r;
          const x = bx * blockSize + c;
          warpFlow[y * N + x] = forced ? 0 : f1[((y - best.sy + N) % N) * N + ((x - best.sx + N) % N)];
        }
      }
    }
  }

  const bands = (res) => {
    const coefs = dwt2(res, N, LEVELS, HAAR.h);
    const out = [];
    for (let lev = 0; lev < LEVELS; lev++) {
      const M = N >> lev;
      const half = M >> 1;
      let e = 0;
      for (let r = half; r < M; r++) for (let c = 0; c < half; c++) e += coefs[r * N + c] ** 2;
      for (let r = 0; r < half; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      for (let r = half; r < M; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      out.push(e);
    }
    let total = 0;
    for (const v of res) total += v * v;
    return { bandEnergy: out, bandFraction: out.map((e) => e / Math.max(total, 1e-30)), total };
  };

  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  const resGlobal = Float64Array.from(f2, (v, i) => v - warpGlobal[i]);
  const resFlow = Float64Array.from(f2, (v, i) => v - warpFlow[i]);
  const g = bands(resGlobal);
  const fl = bands(resFlow);
  return {
    dx,
    dy,
    frameEnergy,
    global: { relResidual: Math.sqrt(g.total / frameEnergy), ...g },
    reflectionAware: { relResidual: Math.sqrt(fl.total / frameEnergy), ...fl },
    forcedBlocks,
    blocks: B * B,
    meanFlow: {
      sx: flow.reduce((s, q) => s + q.sx, 0) / flow.length,
      sy: flow.reduce((s, q) => s + q.sy, 0) / flow.length,
    },
  };
}

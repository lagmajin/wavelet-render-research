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

// Stage 3 (Issue #11): geometry-based reflection image motion. For every pixel
// the primary ray is traced in both frames (camera translated by (dx, dy)); on
// the mirror the reflected ray's hit point is computed for both frames and its
// displacement gives the apparent motion of the reflected image. Pixels whose
// primary or reflected hit changes kind (silhouette, new exposure) are forced.
export function runExpVStage3({ dx = 0.01, dy = 0.006 } = {}) {
  const f1 = render(0, 0);
  const f2 = render(dx, dy);

  const info = (cx, cy, x, y) => {
    const o = [x + cx, y + cy, -1];
    const d = [0, 0, 1];
    let best = null;
    const tm = hitSphere(o, d, MIRROR);
    if (tm !== null) best = { t: tm, kind: "mirror" };
    const te = hitSphere(o, d, EMIT);
    if (te !== null && (best === null || te < best.t)) best = { t: te, kind: "emit" };
    if (d[2] < -1e-9) {
      const tw = (WALL_Z - o[2]) / d[2];
      if (tw > 1e-6 && (best === null || tw < best.t)) best = { t: tw, kind: "wall" };
    }
    if (!best) return { kind: "sky", hit: null };
    const p = [o[0] + best.t * d[0], o[1] + best.t * d[1], o[2] + best.t * d[2]];
    if (best.kind !== "mirror") return { kind: best.kind, hit: p };
    const n = [(p[0] - MIRROR.c[0]) / MIRROR.r, (p[1] - MIRROR.c[1]) / MIRROR.r, (p[2] - MIRROR.c[2]) / MIRROR.r];
    const dn = dot(d, n);
    const refl = [d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1], d[2] - 2 * dn * n[2]];
    // reflected ray target: wall behind or emissive sphere
    let rb = null;
    const te2 = hitSphere(p, refl, EMIT);
    if (te2 !== null) rb = { kind: "emit", hit: [p[0] + te2 * refl[0], p[1] + te2 * refl[1], p[2] + te2 * refl[2]] };
    if (refl[2] < -1e-9) {
      const tw = (WALL_Z - p[2]) / refl[2];
      if (tw > 1e-6 && (rb === null || tw < te2)) rb = { kind: "wall", hit: [p[0] + tw * refl[0], p[1] + tw * refl[1], p[2] + tw * refl[2]] };
    }
    return { kind: "mirror", hit: p, refl: rb };
  };

  const warp = new Float64Array(N * N);
  const mxArr = new Float64Array(N * N);
  const myArr = new Float64Array(N * N);
  const forcedArr = new Uint8Array(N * N);
  const mirrorArr = new Uint8Array(N * N);
  let forced = 0;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N - 0.5;
      const y = (r + 0.5) / N - 0.5;
      const i1 = info(0, 0, x, y);
      const i2 = info(dx, dy, x, y);
      let mx = dx;
      let my = dy;
      if (i1.kind === "mirror" && i2.kind === "mirror" && i1.refl && i2.refl && i1.refl.kind === i2.refl.kind) {
        mirrorArr[r * N + c] = 1;
        mx = i2.refl.hit[0] - i1.refl.hit[0];
        my = i2.refl.hit[1] - i1.refl.hit[1];
      } else if (i1.kind !== i2.kind || (i1.refl && i2.refl && i1.refl.kind !== i2.refl.kind)) {
        forced++;
        forcedArr[r * N + c] = 1;
        warp[r * N + c] = f1[r * N + c];
        continue;
      }
      mxArr[r * N + c] = mx;
      myArr[r * N + c] = my;
      const fx = c + mx * N;
      const fy = r + my * N;
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = fx - x0;
      const ty = fy - y0;
      const g = (yy, xx) => f1[(((yy % N) + N) % N) * N + (((xx % N) + N) % N)];
      warp[r * N + c] =
        (1 - tx) * (1 - ty) * g(y0, x0) + tx * (1 - ty) * g(y0, x0 + 1) + (1 - tx) * ty * g(y0 + 1, x0) + tx * ty * g(y0 + 1, x0 + 1);
    }
  }

  const res = Float64Array.from(f2, (v, i) => v - warp[i]);
  const coefs = dwt2(res, N, LEVELS, HAAR.h);
  const bandEnergy = [];
  for (let lev = 0; lev < LEVELS; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    let e = 0;
    for (let rr = half; rr < M; rr++) for (let cc = 0; cc < half; cc++) e += coefs[rr * N + cc] ** 2;
    for (let rr = 0; rr < half; rr++) for (let cc = half; cc < M; cc++) e += coefs[rr * N + cc] ** 2;
    for (let rr = half; rr < M; rr++) for (let cc = half; cc < M; cc++) e += coefs[rr * N + cc] ** 2;
    bandEnergy.push(e);
  }
  let total = 0;
  for (const v of res) total += v * v;
  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  return {
    dx,
    dy,
    relResidual: Math.sqrt(total / frameEnergy),
    bandEnergy,
    bandFraction: bandEnergy.map((e) => e / Math.max(total, 1e-30)),
    forcedPixels: forced,
    motion: { mx: mxArr, my: myArr },
    forced: forcedArr,
    mirrorMask: mirrorArr,
  };
}

// Stage 4 (Issue #11): replace the per-pixel reflection motion by a smooth
// least-squares polynomial fit (degree 2) over the non-forced pixels, keeping
// the geometry-based forced updates. The per-pixel finite difference is noisy;
// a smooth model should keep the fine-band reduction without the coarse-band
// blow-up.
export function runExpVStage4({ dx = 0.01, dy = 0.006, fit = "box", radius = 4 } = {}) {
  const s3 = runExpVStage3({ dx, dy });
  const f1 = render(0, 0);
  const f2 = render(dx, dy);
  const { mx, my } = s3.motion;
  const forced = s3.forced;

  const terms = 6;
  const M = Array.from({ length: terms }, () => new Float64Array(terms));
  const bx = new Float64Array(terms);
  const by = new Float64Array(terms);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      if (forced[i]) continue;
      if (fit === "polyMirror" && !s3.mirrorMask[i]) continue;
      const x = c / N;
      const y = r / N;
      const p = [1, x, y, x * x, x * y, y * y];
      for (let a = 0; a < terms; a++) {
        for (let b = 0; b < terms; b++) M[a][b] += p[a] * p[b];
        bx[a] += p[a] * mx[i];
        by[a] += p[a] * my[i];
      }
    }
  }
  const gauss = (Ain, b) => {
    const n = b.length;
    const A = Ain.map((row) => Float64Array.from(row));
    const x = Float64Array.from(b);
    for (let k = 0; k < n; k++) {
      let piv = k;
      for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > Math.abs(A[piv][k])) piv = i;
      if (piv !== k) {
        [A[k], A[piv]] = [A[piv], A[k]];
        const t = x[k];
        x[k] = x[piv];
        x[piv] = t;
      }
      for (let i = k + 1; i < n; i++) {
        const fac = A[i][k] / A[k][k];
        for (let j = k; j < n; j++) A[i][j] -= fac * A[k][j];
        x[i] -= fac * x[k];
      }
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i];
      for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j];
      x[i] = s / A[i][i];
    }
    return x;
  };
  const px = gauss(M, bx);
  const py = gauss(M, by);

  // Alternative regularisation: box-average the per-pixel motion field.
  const boxAvg = (arr, rad) => {
    const out = new Float64Array(arr.length);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        let s = 0;
        let cnt = 0;
        for (let dr = -rad; dr <= rad; dr++) {
          for (let dc = -rad; dc <= rad; dc++) {
            s += arr[((((r + dr) % N) + N) % N) * N + ((((c + dc) % N) + N) % N)];
            cnt++;
          }
        }
        out[r * N + c] = s / cnt;
      }
    }
    return out;
  };
  const mxSmooth = fit === "box" ? boxAvg(mx, radius) : null;
  const mySmooth = fit === "box" ? boxAvg(my, radius) : null;

  const warp = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      if (forced[i]) {
        warp[i] = f1[i];
        continue;
      }
      const x = c / N;
      const y = r / N;
      const p = [1, x, y, x * x, x * y, y * y];
      const mxf = fit === "box" ? mxSmooth[i] : fit === "polyMirror" && !s3.mirrorMask[i] ? dx : p.reduce((s, q, k) => s + q * px[k], 0);
      const myf = fit === "box" ? mySmooth[i] : fit === "polyMirror" && !s3.mirrorMask[i] ? dy : p.reduce((s, q, k) => s + q * py[k], 0);
      const fx = c + mxf * N;
      const fy = r + myf * N;
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = fx - x0;
      const ty = fy - y0;
      const g = (yy, xx) => f1[(((yy % N) + N) % N) * N + (((xx % N) + N) % N)];
      warp[i] = (1 - tx) * (1 - ty) * g(y0, x0) + tx * (1 - ty) * g(y0, x0 + 1) + (1 - tx) * ty * g(y0 + 1, x0) + tx * ty * g(y0 + 1, x0 + 1);
    }
  }

  const res = Float64Array.from(f2, (v, i) => v - warp[i]);
  const coefs = dwt2(res, N, LEVELS, HAAR.h);
  const bandEnergy = [];
  for (let lev = 0; lev < LEVELS; lev++) {
    const Msz = N >> lev;
    const half = Msz >> 1;
    let e = 0;
    for (let rr = half; rr < Msz; rr++) for (let cc = 0; cc < half; cc++) e += coefs[rr * N + cc] ** 2;
    for (let rr = 0; rr < half; rr++) for (let cc = half; cc < Msz; cc++) e += coefs[rr * N + cc] ** 2;
    for (let rr = half; rr < Msz; rr++) for (let cc = half; cc < Msz; cc++) e += coefs[rr * N + cc] ** 2;
    bandEnergy.push(e);
  }
  let total = 0;
  for (const v of res) total += v * v;
  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  return {
    dx,
    dy,
    relResidual: Math.sqrt(total / frameEnergy),
    bandEnergy,
    bandFraction: bandEnergy.map((e) => e / Math.max(total, 1e-30)),
    forcedPixels: s3.forcedPixels,
  };
}

// Resampling isolation (Issue #11): with an integer-pixel camera shift the
// reprojection is an exact permutation, so the residual is purely the mirror
// motion mismatch. Comparing its band energies with the fractional-shift case
// isolates the interpolation error.
export function runExpVResampling({ dxPixels = 2, dyPixels = 1 } = {}) {
  const nearestShift = (img, ix, iy) =>
    Float64Array.from({ length: N * N }, (_, i) => {
      const r = Math.floor(i / N);
      const c = i % N;
      return img[(((r - iy) % N) + N) % N * N + ((((c - ix) % N) + N) % N)];
    });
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
    return { total, bandEnergy: out, bandFraction: out.map((e) => e / Math.max(total, 1e-30)) };
  };

  // (a) integer shift: exact warp
  const dxI = dxPixels / N;
  const dyI = dyPixels / N;
  const f1 = render(0, 0);
  const f2i = render(dxI, dyI);
  const warpI = nearestShift(f1, -dxPixels, -dyPixels);
  const resI = Float64Array.from(f2i, (v, i) => v - warpI[i]);
  let frameI = 0;
  for (const v of f2i) frameI += v * v;
  const intRes = bands(resI);

  // (b) fractional shift of the same magnitude class: bilinear warp
  const dxF = 0.01;
  const dyF = 0.006;
  const f2f = render(dxF, dyF);
  const warpF = shiftImage(f1, -dxF * N, -dyF * N);
  const resF = Float64Array.from(f2f, (v, i) => v - warpF[i]);
  let frameF = 0;
  for (const v of f2f) frameF += v * v;
  const fracRes = bands(resF);

  return {
    integer: { dxPixels, dyPixels, relResidual: Math.sqrt(intRes.total / frameI), ...intRes },
    fractional: { dx: dxF, dy: dyF, relResidual: Math.sqrt(fracRes.total / frameF), ...fracRes },
  };
}

// Ideal resampling: Fourier shift. The periodic image is band-limited
// interpolated exactly, so its residual isolates the genuine motion mismatch
// from the interpolation error of the bilinear warp.
function fft1(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k];
        const ui = im[i + k];
        const j2 = i + k + len / 2;
        const vr = re[j2] * cr - im[j2] * ci;
        const vi = re[j2] * ci + im[j2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[j2] = ur - vr; im[j2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
function fft2(re, im, M, inverse) {
  const rowR = new Float64Array(M), rowI = new Float64Array(M);
  for (let y = 0; y < M; y++) {
    for (let x = 0; x < M; x++) { rowR[x] = re[y * M + x]; rowI[x] = im[y * M + x]; }
    fft1(rowR, rowI, inverse);
    for (let x = 0; x < M; x++) { re[y * M + x] = rowR[x]; im[y * M + x] = rowI[x]; }
  }
  const colR = new Float64Array(M), colI = new Float64Array(M);
  for (let x = 0; x < M; x++) {
    for (let y = 0; y < M; y++) { colR[y] = re[y * M + x]; colI[y] = im[y * M + x]; }
    fft1(colR, colI, inverse);
    for (let y = 0; y < M; y++) { re[y * M + x] = colR[y]; im[y * M + x] = colI[y]; }
  }
}
function fourierShift(img, sx, sy) {
  const re = Float64Array.from(img);
  const im = new Float64Array(img.length);
  fft2(re, im, N, false);
  for (let y = 0; y < N; y++) {
    const ky = y <= N / 2 ? y : y - N;
    for (let x = 0; x < N; x++) {
      const kx = x <= N / 2 ? x : x - N;
      const phase = (-2 * Math.PI * (kx * sx + ky * sy)) / N;
      const c = Math.cos(phase);
      const s = Math.sin(phase);
      const i = y * N + x;
      const r2 = re[i] * c - im[i] * s;
      const i2 = re[i] * s + im[i] * c;
      re[i] = r2;
      im[i] = i2;
    }
  }
  fft2(re, im, N, true);
  return re;
}

export function runExpVFourierWarp({ dx = 0.01, dy = 0.006 } = {}) {
  const f1 = render(0, 0);
  const f2 = render(dx, dy);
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
    return { total, bandEnergy: out, bandFraction: out.map((e) => e / Math.max(total, 1e-30)) };
  };
  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  const resB = Float64Array.from(f2, (v, i) => v - shiftImage(f1, -dx * N, -dy * N)[i]);
  const warpF = fourierShift(f1, -dx * N, -dy * N);
  const resF = Float64Array.from(f2, (v, i) => v - warpF[i]);
  const b = bands(resB);
  const q = bands(resF);
  return {
    dx,
    dy,
    bilinear: { relResidual: Math.sqrt(b.total / frameEnergy), ...b },
    fourier: { relResidual: Math.sqrt(q.total / frameEnergy), ...q },
  };
}

// Mask-only treatment (Issue #11): do not try to warp the mirror. Use the
// exact integer camera shift outside the mirror and a forced update inside.
// The residual is then split into the forced region (unavoidable update cost)
// and the rest (should be exact), with per-band energies for both.
export function runExpVMaskOnly({ dxPixels = 2, dyPixels = 1 } = {}) {
  const dx = dxPixels / N;
  const dy = dyPixels / N;
  const s3 = runExpVStage3({ dx, dy });
  const mirror = s3.mirrorMask;
  const f1 = render(0, 0);
  const f2 = render(dx, dy);
  const nearest = (img, ix, iy) =>
    Float64Array.from({ length: N * N }, (_, i) => {
      const r = Math.floor(i / N);
      const c = i % N;
      return img[(((r - iy) % N) + N) % N * N + ((((c - ix) % N) + N) % N)];
    });
  const warped = nearest(f1, -dxPixels, -dyPixels);

  const all = new Float64Array(N * N);
  const inRegion = new Float64Array(N * N);
  const outRegion = new Float64Array(N * N);
  let mirrorCount = 0;
  for (let i = 0; i < N * N; i++) {
    if (mirror[i]) {
      mirrorCount++;
      all[i] = f2[i] - f1[i];
      inRegion[i] = all[i];
    } else {
      all[i] = f2[i] - warped[i];
      outRegion[i] = all[i];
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
    return { total, bandEnergy: out, bandFraction: out.map((e) => e / Math.max(total, 1e-30)) };
  };
  let frameEnergy = 0;
  for (const v of f2) frameEnergy += v * v;
  const A = bands(all);
  const I = bands(inRegion);
  const O = bands(outRegion);
  return {
    dxPixels,
    dyPixels,
    mirrorCount,
    mirrorFraction: mirrorCount / (N * N),
    all: { relResidual: Math.sqrt(A.total / frameEnergy), ...A },
    inMirror: { relResidual: Math.sqrt(I.total / frameEnergy), ...I },
    outMirror: { relResidual: Math.sqrt(O.total / frameEnergy), ...O },
  };
}

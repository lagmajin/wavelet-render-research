// Experiment K2 -- Wavelet Visibility with soft shadows.
//
// Geometry: a disk occluder (radius RD at height H) shadows a receiver plane
// from a disk area light (radius RL at height 1). For a receiver point p the
// visibility is V(p) = 1 - O(p), where O is the fraction of the light disk
// hidden by the occluder. From p the occluder projects onto the light plane as
// a disk of radius RD/H centred at c(p) = (DC - (1-H) p) / H, so O(p) is an
// exact circle-circle intersection area divided by the light area.
//
// Multiresolution bound: over a block, c(p) ranges over a square and the
// intersection area decreases with |c - LC|, whose maximum is attained at a
// corner. Hence O(p) >= O_min(block) for all p in the block and
// V(p) <= 1 - O_min. Shading is skipped only when this upper bound is <= tau,
// so the error from skipping is controlled by tau (and is exactly zero for
// tau = 0, where only the umbra is skipped).
//
// This bound is rigorous: the sampled-light version was rejected because a
// sample fraction is not a lower bound on the true occluded fraction.

import { sceneField } from "../src/fields.mjs";

const H = 0.5;
const RD = 0.15;
const DC = [0.5, 0.5];
const LC = [0.35, 0.3];
const RL = 0.12;

function circleIntersection(r1, r2, d) {
  if (d >= r1 + r2) return 0;
  if (d <= Math.abs(r1 - r2)) return Math.PI * Math.min(r1, r2) ** 2;
  const a1 = r1 * r1 * Math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1));
  const a2 = r2 * r2 * Math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2));
  const a3 = 0.5 * Math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2));
  return a1 + a2 - a3;
}

const OCCLUDED_RADIUS_ON_LIGHT = RD / H;

function occludedFraction(x, y) {
  const cx = (DC[0] - (1 - H) * x) / H;
  const cy = (DC[1] - (1 - H) * y) / H;
  const d = Math.hypot(cx - LC[0], cy - LC[1]);
  return circleIntersection(RL, OCCLUDED_RADIUS_ON_LIGHT, d) / (Math.PI * RL * RL);
}

// Upper bound of V on a block: the occluded fraction is at least the value at
// the farthest corner of the mapped block.
function visibilityUpperBound(x0, x1, y0, y1) {
  let dMax = 0;
  for (const [x, y] of [
    [x0, y0],
    [x1, y0],
    [x0, y1],
    [x1, y1],
  ]) {
    const cx = (DC[0] - (1 - H) * x) / H;
    const cy = (DC[1] - (1 - H) * y) / H;
    dMax = Math.max(dMax, Math.hypot(cx - LC[0], cy - LC[1]));
  }
  return 1 - circleIntersection(RL, OCCLUDED_RADIUS_ON_LIGHT, dMax) / (Math.PI * RL * RL);
}

export function runExpKSoft({ N = 128, tolerances = [0, 0.01, 0.05, 0.1] } = {}) {
  const ref = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N;
      const y = (r + 0.5) / N;
      ref[r * N + c] = (1 - occludedFraction(x, y)) * sceneField(x, y);
    }
  }
  let ref2 = 0;
  for (const v of ref) ref2 += v * v;

  const rows = [];
  for (const tau of tolerances) {
    const mask = new Uint8Array(N * N);
    let tests = 0;
    let skipped = 0;
    let shaded = 0;
    const walk = (ox, oy, size) => {
      tests++;
      const vmax = visibilityUpperBound(ox / N, (ox + size) / N, oy / N, (oy + size) / N);
      if (vmax <= tau) {
        for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) mask[(oy + r) * N + ox + c] = 1;
        skipped += size * size;
        return;
      }
      if (size === 1) {
        shaded++;
        return;
      }
      const half = size / 2;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(ox + dc * half, oy + dr * half, half);
    };
    walk(0, 0, N);

    let err2 = 0;
    for (let i = 0; i < ref.length; i++) if (mask[i]) err2 += ref[i] * ref[i];
    rows.push({
      tau,
      skippedFraction: skipped / (N * N),
      shadedEvaluations: shaded,
      blockTests: tests,
      relError: Math.sqrt(err2 / ref2),
    });
  }

  return { N, rows };
}

// 3D occluders: several spheres at different depths shadow the receiver plane
// from the same disk area light. For each sphere the projection onto the light
// plane is again a disk, so the exact single-sphere occluded fraction applies;
// the union of spheres occludes at least the maximum of the individual
// fractions, which gives a rigorous block upper bound V <= 1 - max_i O_i
// evaluated at the farthest corner. The reference visibility is a 256-sample
// estimate (the union area has no simple closed form).
function lightSamples(n, center, radius) {
  const pts = [];
  const golden = 2.399963229728653;
  for (let i = 0; i < n; i++) {
    const r = radius * Math.sqrt((i + 0.5) / n);
    const th = i * golden;
    pts.push([center[0] + r * Math.cos(th), center[1] + r * Math.sin(th)]);
  }
  return pts;
}

export function runExpKSoft3D({ N = 128, samplesLight = 256, tolerances = [0, 0.01, 0.05, 0.1] } = {}) {
  const spheres = [
    { x: 0.4, y: 0.45, h: 0.35, r: 0.12 },
    { x: 0.65, y: 0.55, h: 0.6, r: 0.1 },
    { x: 0.3, y: 0.7, h: 0.2, r: 0.08 },
  ];
  const LC = [0.35, 0.3];
  const RL = 0.12;
  const light = lightSamples(samplesLight, LC, RL);

  const occFracAt = (s, d) => circleIntersection(RL, s.r / s.h, d) / (Math.PI * RL * RL);
  const cornerDist = (s, x, y) => Math.hypot((s.x - (1 - s.h) * x) / s.h - LC[0], (s.y - (1 - s.h) * y) / s.h - LC[1]);

  const vRef = (p) => {
    let occ = 0;
    for (const q of light) {
      for (const s of spheres) {
        const mx = s.h * q[0] + (1 - s.h) * p[0];
        const my = s.h * q[1] + (1 - s.h) * p[1];
        if (Math.hypot(mx - s.x, my - s.y) < s.r) {
          occ++;
          break;
        }
      }
    }
    return 1 - occ / light.length;
  };
  const vUpper = (x0, x1, y0, y1) => {
    let best = 0;
    for (const s of spheres) {
      let dMax = 0;
      for (const [x, y] of [
        [x0, y0],
        [x1, y0],
        [x0, y1],
        [x1, y1],
      ]) {
        dMax = Math.max(dMax, cornerDist(s, x, y));
      }
      best = Math.max(best, occFracAt(s, dMax));
    }
    return 1 - best;
  };

  const ref = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      ref[r * N + c] = vRef([(c + 0.5) / N, (r + 0.5) / N]) * sceneField((c + 0.5) / N, (r + 0.5) / N);
    }
  }
  let ref2 = 0;
  for (const v of ref) ref2 += v * v;

  const rows = [];
  for (const tau of tolerances) {
    const mask = new Uint8Array(N * N);
    let tests = 0;
    let skipped = 0;
    const walk = (ox, oy, size) => {
      tests++;
      const vmax = vUpper(ox / N, (ox + size) / N, oy / N, (oy + size) / N);
      if (vmax <= tau) {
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
    for (let i = 0; i < ref.length; i++) if (mask[i]) err2 += ref[i] * ref[i];
    rows.push({ tau, skippedFraction: skipped / (N * N), blockTests: tests, relError: Math.sqrt(err2 / ref2) });
  }
  return { N, samplesLight, rows };
}

// Two occluders with a tighter analytic bound. For a block:
//   A_i(p) = area(sphere i's shadow disk inside the light) is decreasing in
//   d_i(p) = |c_i(p) - LC|, so A_i >= A_i(dMax) and A_i <= A_i(dMin)
//   (dMax from the farthest corner, dMin from the exact separable QP).
// The union obeys  area >= max(A1, A2)  and, by inclusion-exclusion with the
// upper bound min(A1max, A2max) on the pair overlap,
//   area >= A1min + A2min - min(A1max, A2max).
// We take the max of the two bounds. Reference visibility is a 256-sample
// estimate.
export function runExpKPairs({ N = 128, samplesLight = 256, tolerances = [0, 0.01, 0.05, 0.1] } = {}) {
  const spheres = [
    { x: 0.4, y: 0.45, h: 0.35, r: 0.12 },
    { x: 0.65, y: 0.55, h: 0.6, r: 0.1 },
  ];
  const LC = [0.35, 0.3];
  const RL = 0.12;
  const light = lightSamples(samplesLight, LC, RL);

  const vRef = (p) => {
    let occ = 0;
    for (const q of light) {
      for (const s of spheres) {
        const mx = s.h * q[0] + (1 - s.h) * p[0];
        const my = s.h * q[1] + (1 - s.h) * p[1];
        if (Math.hypot(mx - s.x, my - s.y) < s.r) {
          occ++;
          break;
        }
      }
    }
    return 1 - occ / light.length;
  };

  const distRange = (s, x0, x1, y0, y1) => {
    // c(p) = (s.xy - (1-h) p)/h ; q = c0 - LC, g = -(1-h)/h (scalar)
    const g = -(1 - s.h) / s.h;
    let dMax = 0;
    let dMin = Infinity;
    for (const [x, y] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
      const cx = (s.x - (1 - s.h) * x) / s.h;
      const cy = (s.y - (1 - s.h) * y) / s.h;
      dMax = Math.max(dMax, Math.hypot(cx - LC[0], cy - LC[1]));
    }
    // exact min of |q + g p|^2 over the box, separable per coordinate
    const qx = s.x / s.h - LC[0];
    const qy = s.y / s.h - LC[1];
    const px = Math.min(Math.max(-qx / g, x0), x1);
    const py = Math.min(Math.max(-qy / g, y0), y1);
    dMin = Math.hypot(qx + g * px, qy + g * py);
    return { dMin, dMax };
  };

  const occAt = (s, d) => circleIntersection(RL, s.r / s.h, d) / (Math.PI * RL * RL);

  const bounds = (x0, x1, y0, y1) => {
    const ranges = spheres.map((s) => distRange(s, x0, x1, y0, y1));
    const aMin = ranges.map((r, i) => occAt(spheres[i], r.dMax));
    const aMax = ranges.map((r, i) => occAt(spheres[i], r.dMin));
    // Max distance between the two projected centres is a corner maximum;
    // the lens area decreases with it, so its minimum needs the exact min of
    // |a0 + g p| over the box (separable clamp).
    const [s1, s2] = spheres;
    const qx = s1.x / s1.h - s2.x / s2.h;
    const qy = s1.y / s1.h - s2.y / s2.h;
    const g = -(1 - s1.h) / s1.h + (1 - s2.h) / s2.h;
    const px = Math.min(Math.max(-qx / g, x0), x1);
    const py = Math.min(Math.max(-qy / g, y0), y1);
    const dMin12 = Math.hypot(qx + g * px, qy + g * py);
    const a12Max = circleIntersection(s1.r / s1.h, s2.r / s2.h, dMin12) / (Math.PI * RL * RL);
    const maxBound = Math.max(aMin[0], aMin[1]);
    const inclBound = aMin[0] + aMin[1] - Math.min(a12Max, aMax[0], aMax[1]);
    return { maxBound, inclBound: Math.max(maxBound, inclBound) };
  };

  const ref = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) ref[r * N + c] = vRef([(c + 0.5) / N, (r + 0.5) / N]) * sceneField((c + 0.5) / N, (r + 0.5) / N);
  }
  let ref2 = 0;
  for (const v of ref) ref2 += v * v;

  const rows = [];
  for (const which of ["max", "inclusion"]) {
    for (const tau of tolerances) {
      const mask = new Uint8Array(N * N);
      let skipped = 0;
      const walk = (ox, oy, size) => {
        const { maxBound, inclBound } = bounds(ox / N, (ox + size) / N, oy / N, (oy + size) / N);
        const oMin = which === "max" ? maxBound : inclBound;
        if (1 - oMin <= tau) {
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
      for (let i = 0; i < ref.length; i++) if (mask[i]) err2 += ref[i] * ref[i];
      rows.push({ bound: which, tau, skippedFraction: skipped / (N * N), relError: Math.sqrt(err2 / ref2) });
    }
  }
  return { N, samplesLight, rows };
}

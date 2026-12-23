// Experiment L -- Wavelet Transport.
//
// Advection on the torus:  du/dt + v . grad u = 0,  exact solution
// u(x, t) = u0(x - v t). Time stepping uses a semi-Lagrangian update
// (back-trace + bilinear interpolation), which is unconditionally stable.
//
// Wavelet-adaptive variant: after every step the field is projected onto the
// M largest Haar/D4 detail coefficients (plus the approximation block). The
// solver then only carries M coefficients, i.e. (1 - M/P) of the coefficient
// work is skipped each step. The error is measured against the exact solution.
//
// Controls:
//   adaptive  -- threshold every step (errors can accumulate)
//   posthoc   -- full time stepping, threshold only at the end (pure
//                compression of the final frame)
//   full      -- no thresholding (fraction = 1)

import { HAAR, D4, dwt2, idwt2, rankDetails, composeKept, approxMask } from "../src/wavelets.mjs";
import { sceneField, checkerField } from "../src/fields.mjs";

const frac = (v) => v - Math.floor(v);

function sampleField(fn, N) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) img[r * N + c] = fn((c + 0.5) / N, (r + 0.5) / N);
  }
  return img;
}

// Catmull-Rom bicubic interpolation (less diffusive than bilinear).
function cubicWeights(t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return [
    -0.5 * t3 + t2 - 0.5 * t,
    1.5 * t3 - 2.5 * t2 + 1,
    -1.5 * t3 + 2 * t2 + 0.5 * t,
    0.5 * t3 - 0.5 * t2,
  ];
}

function bicubic(u, N, x, y) {
  const fx = x * N - 0.5;
  const fy = y * N - 0.5;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const wx = cubicWeights(fx - x0);
  const wy = cubicWeights(fy - y0);
  const g = (r, c) => u[(((r % N) + N) % N) * N + (((c % N) + N) % N)];
  let s = 0;
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) s += wx[i] * wy[j] * g(y0 - 1 + j, x0 - 1 + i);
  }
  return s;
}

function semiLagrangianStep(u, N, vx, vy, dt) {
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N - vx * dt;
      const y = (r + 0.5) / N - vy * dt;
      out[r * N + c] = bicubic(u, N, frac(x), frac(y));
    }
  }
  return out;
}

function relError(a, b) {
  let err2 = 0;
  let ref2 = 0;
  for (let i = 0; i < a.length; i++) {
    err2 += (a[i] - b[i]) ** 2;
    ref2 += a[i] * a[i];
  }
  return Math.sqrt(err2 / ref2);
}

export function runExpL({
  N = 128,
  levels = 6,
  T = 1,
  dt = 0.02,
  vx = 0.1,
  vy = 0.05,
  fractions = [0.01, 0.02, 0.05, 0.1, 0.25, 1.0],
} = {}) {
  const steps = Math.round(T / dt);
  const u0 = sampleField(sceneField, N);
  const exact = sampleField((x, y) => sceneField(frac(x - vx * T), frac(y - vy * T)), N);
  const K = N >> levels;
  const totalDetails = N * N - K * K;

  const rows = [];
  for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
    const mask = approxMask(N, levels);
    for (const p of fractions) {
      const M = Math.round(p * totalDetails);

      // Adaptive: threshold after every step.
      let u = Float64Array.from(u0);
      for (let s = 0; s < steps; s++) {
        u = semiLagrangianStep(u, N, vx, vy, dt);
        if (p < 1) {
          const coefs = dwt2(u, N, levels, bank.h);
          const ranked = rankDetails(coefs, N, levels);
          u = idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, bank.h);
        }
      }
      const adaptiveError = relError(u, exact);

      // Post-hoc: full stepping, threshold only at the end.
      let uFull = Float64Array.from(u0);
      for (let s = 0; s < steps; s++) uFull = semiLagrangianStep(uFull, N, vx, vy, dt);
      let posthocError = 0;
      if (p < 1) {
        const coefs = dwt2(uFull, N, levels, bank.h);
        const ranked = rankDetails(coefs, N, levels);
        posthocError = relError(idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, bank.h), exact);
      } else {
        posthocError = relError(uFull, exact);
      }

      rows.push({
        bank: bankName,
        fraction: p,
        keptCoefficients: M + K * K,
        adaptiveError,
        posthocError,
      });
    }
  }

  return { N, levels, T, dt, steps, vx, vy, rows };
}

// Rate-distortion allocation across frames: at a fixed total coefficient
// budget B, compare keeping B/T coefficients per frame (rate uniform) with
// allocating B coefficients to the globally largest squared coefficients
// (RD-optimal greedy allocation). Two sequences are used:
//   pan   -- a pure translation (statistically homogeneous frames)
//   mixed -- the first half is the scene field, the second half the harder
//            checkerboard (heterogeneous frames, where allocation can pay off)
export function runExpLRD({
  N = 128,
  levels = 6,
  T = 8,
  vx = 0.01,
  vy = 0.006,
  sequences = ["pan", "mixed"],
  totalRates = [128, 512, 2048, 8192],
} = {}) {
  const rows = [];
  for (const sequence of sequences) {
    const seq = [];
    for (let t = 0; t < T; t++) {
      const fn = sequence === "mixed" && t >= T / 2 ? checkerField : sceneField;
      seq.push(sampleField((x, y) => fn(frac(x - vx * t), frac(y - vy * t)), N));
    }
    const coefs = seq.map((f) => dwt2(f, N, levels, HAAR.h));
    const ranked = coefs.map((c) => rankDetails(c, N, levels));

    const entries = [];
    for (let t = 0; t < T; t++) {
      for (let k = 0; k < ranked[t].length; k++) entries.push({ gain: ranked[t][k].v ** 2, t, k });
    }
    entries.sort((a, b) => b.gain - a.gain);

    let energy = 0;
    for (const f of seq) for (const v of f) energy += v * v;

    for (const B of totalRates) {
      const perFrame = Math.max(0, Math.floor(B / T));
      let numU = 0;
      for (let t = 0; t < T; t++) {
        const rec = idwt2(composeKept(coefs[t], N, levels, ranked[t], perFrame), N, levels, HAAR.h);
        for (let i = 0; i < rec.length; i++) numU += (seq[t][i] - rec[i]) ** 2;
      }
      const eUniform = numU / energy;

      const counts = new Array(T).fill(0);
      for (let j = 0; j < Math.min(B, entries.length); j++) counts[entries[j].t]++;
      let numRD = 0;
      for (let t = 0; t < T; t++) {
        const rec = idwt2(composeKept(coefs[t], N, levels, ranked[t], counts[t]), N, levels, HAAR.h);
        for (let i = 0; i < rec.length; i++) numRD += (seq[t][i] - rec[i]) ** 2;
      }
      const eRD = numRD / energy;

      rows.push({ sequence, totalRate: B, uniform: eUniform, rateDistortion: eRD, gain: eUniform / eRD, counts });
    }
  }
  return { N, T, totalRates, rows };
}
// Coefficient-level adaptive update in the time loop: after each advection
// step keep the smallest number of detail coefficients whose discarded energy
// is below eps times the frame energy (distortion-driven RD stopping rule).
// The resulting total rate is then given to a fixed-M scheme and both are
// compared against the exact solution.
export function runExpLAdaptive({
  N = 128,
  levels = 6,
  steps = 50,
  dt = 0.02,
  vx = 0.1,
  vy = 0.05,
  eps = 0.01,
} = {}) {
  const u0 = sampleField(sceneField, N);
  let E0 = 0;
  for (const v of u0) E0 += v * v;
  const exact = sampleField((x, y) => sceneField(frac(x - vx * steps * dt), frac(y - vy * steps * dt)), N);

  const run = (rule) => {
    let u = Float64Array.from(u0);
    let totalKept = 0;
    const keptPerStep = [];
    for (let s = 0; s < steps; s++) {
      u = semiLagrangianStep(u, N, vx, vy, dt);
      const coefs = dwt2(u, N, levels, HAAR.h);
      const ranked = rankDetails(coefs, N, levels);
      let M;
      if (rule === "adaptive") {
        // Fixed distortion target from the initial frame: a target that
        // shrinks with the (already pruned) frame energy collapses the
        // representation.
        const energy = E0;
        let tail = 0;
        for (const q of ranked) tail += q.v * q.v;
        M = ranked.length;
        for (let m = 0; m < ranked.length; m++) {
          if (tail <= eps * energy) {
            M = m;
            break;
          }
          tail -= ranked[m].v * ranked[m].v;
        }
      } else {
        M = rule;
      }
      u = idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, HAAR.h);
      totalKept += M;
      keptPerStep.push(M);
    }
    return { error: relError(u, exact), meanRate: totalKept / steps, keptPerStep };
  };

  const adaptive = run("adaptive");
  const fixed = run(Math.round(adaptive.meanRate));
  return {
    N,
    steps,
    eps,
    adaptive: { error: adaptive.error, meanRate: adaptive.meanRate },
    fixed: { error: fixed.error, meanRate: fixed.meanRate },
    gain: fixed.error / adaptive.error,
    keptPerStep: adaptive.keptPerStep,
  };
}

// Error-feedback RD allocation: the total distortion budget Dtot = eps * E0
// is spread over the remaining steps. At step s the allowance is
// (Dtot - accumulated) / (steps - s), where accumulated is the energy already
// discarded. This feeds the realised error back into the target instead of
// using a constant per-step target.
export function runExpLAdaptiveFB({
  N = 128,
  levels = 6,
  steps = 50,
  dt = 0.02,
  vx = 0.1,
  vy = 0.05,
  eps = 0.01,
} = {}) {
  const u0 = sampleField(sceneField, N);
  let E0 = 0;
  for (const v of u0) E0 += v * v;
  const Dtot = eps * E0;
  const exact = sampleField((x, y) => sceneField(frac(x - vx * steps * dt), frac(y - vy * steps * dt)), N);

  const run = (rule) => {
    let u = Float64Array.from(u0);
    let totalKept = 0;
    let accumulated = 0;
    const keptPerStep = [];
    for (let s = 0; s < steps; s++) {
      u = semiLagrangianStep(u, N, vx, vy, dt);
      const coefs = dwt2(u, N, levels, HAAR.h);
      const ranked = rankDetails(coefs, N, levels);
      let M;
      if (rule === "feedback") {
        const remaining = steps - s;
        const allowance = Math.max(0, (Dtot - accumulated) / remaining);
        let tail = 0;
        for (const q of ranked) tail += q.v * q.v;
        M = ranked.length;
        for (let m = 0; m < ranked.length; m++) {
          if (tail <= allowance) {
            M = m;
            break;
          }
          tail -= ranked[m].v * ranked[m].v;
        }
        accumulated += tail;
      } else {
        M = rule;
      }
      u = idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, HAAR.h);
      totalKept += M;
      keptPerStep.push(M);
    }
    return { error: relError(u, exact), meanRate: totalKept / steps, keptPerStep };
  };

  const adaptive = run("feedback");
  const fixed = run(Math.round(adaptive.meanRate));
  return {
    N,
    steps,
    eps,
    adaptive: { error: adaptive.error, meanRate: adaptive.meanRate },
    fixed: { error: fixed.error, meanRate: fixed.meanRate },
    gain: fixed.error / adaptive.error,
    keptPerStep: adaptive.keptPerStep,
  };
}

// Scheme comparison at equal cost: semi-Lagrangian (bicubic back-trace) versus
// first-order upwind finite differences, each with and without per-step
// wavelet thresholding at the same coefficient fraction. The question is not
// only which scheme is more accurate but which one tolerates pruning better.
function upwindStep(u, N, vx, vy, dt) {
  const h = 1 / N;
  const cx = (vx * dt) / h;
  const cy = (vy * dt) / h;
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const v = u[r * N + c];
      out[r * N + c] = v - cx * (v - u[r * N + ((c - 1 + N) % N)]) - cy * (v - u[((r - 1 + N) % N) * N + c]);
    }
  }
  return out;
}

export function runExpLSchemes({
  N = 128,
  levels = 6,
  steps = 50,
  dt = 0.02,
  vx = 0.1,
  vy = 0.05,
  fractions = [0.05, 0.25],
} = {}) {
  const u0 = sampleField(sceneField, N);
  const exact = sampleField((x, y) => sceneField(frac(x - vx * steps * dt), frac(y - vy * steps * dt)), N);
  const rows = [];
  for (const scheme of ["semi-Lagrangian", "upwind"]) {
    const step = (u) => (scheme === "upwind" ? upwindStep(u, N, vx, vy, dt) : semiLagrangianStep(u, N, vx, vy, dt));
    let u = Float64Array.from(u0);
    for (let s = 0; s < steps; s++) u = step(u);
    const fullError = relError(u, exact);
    rows.push({ scheme, fraction: 1, error: fullError });
    for (const p of fractions) {
      let up = Float64Array.from(u0);
      for (let s = 0; s < steps; s++) {
        up = step(up);
        const coefs = dwt2(up, N, levels, HAAR.h);
        const ranked = rankDetails(coefs, N, levels);
        const M = Math.round(p * ranked.length);
        up = idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, HAAR.h);
      }
      rows.push({ scheme, fraction: p, error: relError(up, exact), ratio: relError(up, exact) / fullError });
    }
  }
  return { N, steps, dt, vx, vy, fractions, rows };
}

// Localized content: a few Gaussian blobs. For a localized field the active
// coefficient set stays small under advection, unlike the full-domain scene,
// so the adaptive mesh has something real to exploit.
const blobsField = (x, y) => {
  let v = 0;
  for (const [cx, cy] of [
    [0.3, 0.35],
    [0.6, 0.55],
    [0.45, 0.75],
  ]) {
    v += Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.04 * 0.04));
  }
  return Math.min(1, v);
};

export function runExpLLocalized({
  N = 128,
  levels = 6,
  T = 1,
  dt = 0.02,
  vx = 0.1,
  vy = 0.05,
  fractions = [0.005, 0.01, 0.02, 0.05, 0.1],
} = {}) {
  const steps = Math.round(T / dt);
  const u0 = sampleField(blobsField, N);
  const exact = sampleField((x, y) => blobsField(frac(x - vx * T), frac(y - vy * T)), N);
  const rows = [];
  for (const p of fractions) {
    let u = Float64Array.from(u0);
    for (let s = 0; s < steps; s++) {
      u = semiLagrangianStep(u, N, vx, vy, dt);
      const coefs = dwt2(u, N, levels, HAAR.h);
      const ranked = rankDetails(coefs, N, levels);
      const M = Math.round(p * ranked.length);
      u = idwt2(composeKept(coefs, N, levels, ranked, M), N, levels, HAAR.h);
    }
    rows.push({ fraction: p, error: relError(u, exact), kept: Math.round(p * (N * N - (N >> levels) ** 2)) });
  }
  return { N, steps, fractions, rows };
}

// Wavelet-based adaptive time step: dt is set from the finest significant
// detail scale (support size of the finest level whose detail energy exceeds
// eps of the total), so smooth frames take large steps and sharp ones small
// steps. Compared with a fixed step at the same number of steps.
export function runExpLAdaptiveDt({
  N = 128,
  levels = 6,
  T = 1,
  vx = 0.1,
  vy = 0.05,
  eps = 0.01,
  C = 1,
  maxDt = 0.05,
  minDt = 0.002,
} = {}) {
  const u0 = sampleField(sceneField, N);
  const exact = sampleField((x, y) => sceneField(frac(x - vx * T), frac(y - vy * T)), N);
  const speed = Math.hypot(vx, vy);

  const finestSignificant = (u) => {
    const coefs = dwt2(u, N, levels, HAAR.h);
    let totalE = 0;
    const perLevel = new Array(levels).fill(0);
    for (let lev = 0; lev < levels; lev++) {
      const M = N >> lev;
      const half = M >> 1;
      let e = 0;
      for (let r = half; r < M; r++) for (let c = 0; c < half; c++) e += coefs[r * N + c] ** 2;
      for (let r = 0; r < half; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      for (let r = half; r < M; r++) for (let c = half; c < M; c++) e += coefs[r * N + c] ** 2;
      perLevel[lev] = e;
      totalE += e;
    }
    for (let lev = 0; lev < levels; lev++) if (perLevel[lev] > eps * totalE) return lev;
    return levels - 1;
  };

  let u = Float64Array.from(u0);
  let t = 0;
  let steps = 0;
  const dts = [];
  while (t < T - 1e-12) {
    const lev = finestSignificant(u);
    const cell = 2 ** (lev + 1) / N;
    let dt = Math.min(maxDt, Math.max(minDt, (C * cell) / speed));
    if (t + dt > T) dt = T - t;
    u = semiLagrangianStep(u, N, vx, vy, dt);
    t += dt;
    steps++;
    dts.push(dt);
  }
  const adaptiveError = relError(u, exact);

  const fixedCurve = [];
  for (const S of [Math.max(1, Math.round(steps * 0.5)), steps, Math.round(steps * 2)]) {
    let uf = Float64Array.from(u0);
    const dt = T / S;
    for (let i = 0; i < S; i++) uf = semiLagrangianStep(uf, N, vx, vy, dt);
    fixedCurve.push({ steps: S, error: relError(uf, exact) });
  }
  return { N, steps, adaptiveError, meanDt: dts.reduce((a, b) => a + b, 0) / dts.length, fixedCurve };
}

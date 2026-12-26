// Experiment X -- wavelet compression of a white-LED SPD (Issue #21).
//
// Question: does keeping the largest-|c| Haar coefficients of an LED
// spectral power distribution preserve the blue pump peak and the colours
// of *unknown* reflective patches, or does contribution-aware selection
// (score = |c| x Lab impact of that basis vector) do better at the same
// number of stored values? Second control: equally spaced samples with
// linear interpolation, same storage count.
//
// Setup
//   SPD on 128 wavelengths, 380..730 nm. Five synthetic sources: four smooth
//   phosphor LEDs (cool / neutral / warm / violet-pump) plus a resolution-
//   limited three-line "laser" stress SPD (450/532/638 nm, sigma ~2 nm, about
//   one 2.76 nm grid bin per line) to probe ringing/negatives the smooth LEDs
//   cannot; each normalised to Y = 100. The laser SPD is not a calibrated device.
//   Reflectances: smooth pigment-like and narrowband dye-like spectra.
//   A *training* patch set (seed A) defines the contribution score; all
//   reported colour errors are on a disjoint *test* set (seed B), which
//   stands in for the unknown colour charts of the Issue.
//   Lab reference white = perfect diffuser under the ORIGINAL SPD,
//   used for both original and reconstructed colours.
//   DeltaE00 is reported as max / mean over test patches; the white
//   point itself is reported separately in xy (chromaticity != CCT).
//
// Methods (same storage count K = 1 scaling + (K-1) details)
//   magnitude : top-(K-1) details by |c|.
//   contribW  : top-(K-1) details by |c| * ||J_white M psi||, M = CMF
//               (illuminant white only, no reflectance knowledge).
//   contribP  : same but averaged over the training patches,
//               sqrt(mean_p ||J_p M_p psi||^2); test patches unseen.
//   uniform   : K equally spaced SPD samples, linear interpolation.

import { HAAR, dwt1, idwt1 } from "../src/wavelets.mjs";
import { wavelengthGrid, cmfGrid, xyzOf, xyYOf, labOf, deltaE00, labJacobian } from "../src/spectrum.mjs";
import { mulberry32 } from "../src/rng.mjs";

const gauss = (lam, c, s, a) => a * Math.exp(-((lam - c) ** 2) / (2 * s * s));
const sigmoid = (lam, c, w) => 1 / (1 + Math.exp(-(lam - c) / w));

function makeSPD(waves, kind) {
  const S = new Float64Array(waves.length);
  for (let i = 0; i < waves.length; i++) {
    const w = waves[i];
    if (kind === "cool") S[i] = gauss(w, 450, 11, 1.0) + gauss(w, 565, 62, 0.52) + gauss(w, 620, 26, 0.18);
    else if (kind === "neutral") S[i] = gauss(w, 450, 13, 0.82) + gauss(w, 555, 58, 0.60) + gauss(w, 625, 30, 0.34) + gauss(w, 490, 30, 0.10);
    else if (kind === "warm") S[i] = gauss(w, 452, 14, 0.62) + gauss(w, 560, 55, 0.58) + gauss(w, 625, 34, 0.52) + gauss(w, 660, 30, 0.22);
    else if (kind === "violet") S[i] = gauss(w, 405, 9, 0.85) + gauss(w, 455, 14, 0.42) + gauss(w, 535, 30, 0.30) + gauss(w, 575, 55, 0.55) + gauss(w, 635, 32, 0.38);
    else if (kind === "laser") S[i] = gauss(w, 450, 2.0, 1.0) + gauss(w, 532, 2.2, 0.85) + gauss(w, 638, 2.4, 0.9);
    else throw new Error(`unknown SPD ${kind}`);
  }
  return S;
}

function makePatches(waves, seed, count) {
  const rnd = mulberry32(seed);
  const patches = [];
  for (let p = 0; p < count; p++) {
    const type = p % 4;
    const R = new Float64Array(waves.length);
    const c1 = 420 + rnd() * 280, s1 = 18 + rnd() * 70;
    const c2 = 420 + rnd() * 280, s2 = 15 + rnd() * 55;
    const level = 0.08 + rnd() * 0.55;
    for (let i = 0; i < waves.length; i++) {
      const w = waves[i];
      let v;
      if (type === 0) v = level + 0.45 * Math.exp(-((w - c1) ** 2) / (2 * s1 * s1)); // broad pigment band
      else if (type === 1) v = level + 0.55 * sigmoid(w, c1, 6 + rnd() * 0) * (1 - sigmoid(w, c2 > c1 ? c2 : c1 + 60, 8)); // band-pass edge dye
      else if (type === 2) v = level + 0.5 * Math.exp(-((w - c1) ** 2) / (2 * (7 + rnd() * 6) ** 2)) + 0.3 * Math.exp(-((w - c2) ** 2) / (2 * s2 * s2)); // narrowband dye
      else v = level + 0.25 * Math.sin((w - 380) / (28 + rnd() * 40) + rnd() * 6) ** 2; // wavy (stress case)
      R[i] = Math.min(0.96, Math.max(0.02, v));
    }
    patches.push(R);
  }
  return patches;
}

// Full Haar transform (all levels) and its inverse, 1D.
function haarFull(x) {
  let cur = Float64Array.from(x);
  const levels = [];
  while (cur.length > 1) {
    const { a, d } = dwt1(cur, HAAR.h);
    levels.push({ a, d });
    cur = a;
  }
  // Dyadic layout: [scaling, coarsest details, ..., finest details].
  const layout = new Float64Array(x.length);
  layout[0] = cur[0];
  let offset = 1;
  for (let lev = levels.length - 1; lev >= 0; lev--) {
    const d = levels[lev].d;
    for (let i = 0; i < d.length; i++) layout[offset + i] = d[i];
    offset += d.length;
  }
  return layout;
}

function haarFullInverse(layout) {
  const N = layout.length;
  const levels = Math.log2(N);
  let cur = new Float64Array([layout[0]]);
  let offset = 1;
  const details = [];
  for (let lev = 0; lev < levels; lev++) {
    const len = 1 << lev; // coarsest detail block first: 1, 2, 4, ...
    details.push(layout.subarray(offset, offset + len));
    offset += len;
  }
  // details[0] is coarsest
  for (let lev = 0; lev < levels; lev++) cur = idwt1(cur, details[lev], HAAR.h);
  return cur;
}

// Basis matrix psi_k = inverse transform of unit vector e_k, as columns.
function haarBasis(N) {
  const cols = [];
  for (let k = 0; k < N; k++) {
    const e = new Float64Array(N); e[k] = 1;
    cols.push(haarFullInverse(e));
  }
  return cols;
}

function normalizeY(S, cmf, step, target = 100) {
  const Y = xyzOf(S, cmf, step)[1];
  const f = target / Y;
  return S.map((v) => v * f);
}

function uniformReconstruct(S, K) {
  const N = S.length;
  const idx = [];
  for (let j = 0; j < K; j++) idx.push(Math.round((j * (N - 1)) / (K - 1 || 1)));
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let j = 0;
    while (j < idx.length - 2 && idx[j + 1] < i) j++;
    const i0 = idx[j], i1 = idx[Math.min(j + 1, idx.length - 1)];
    const f = i1 === i0 ? 0 : (i - i0) / (i1 - i0);
    out[i] = S[i0] * (1 - f) + S[i1] * f;
    if (i <= i0) out[i] = S[i0];
  }
  out[0] = S[0]; out[N - 1] = S[N - 1];
  return out;
}

function keepTop(coefs, rankedIdx, K) {
  const out = new Float64Array(coefs.length);
  out[0] = coefs[0];
  for (let j = 0; j < K - 1; j++) out[rankedIdx[j]] = coefs[rankedIdx[j]];
  return haarFullInverse(out);
}

export function runExpX({ N = 128, Ks = [2, 4, 8, 16, 32, 64], trainSeed = 20261226, testSeed = 777, reps = 200 } = {}) {
  const waves = wavelengthGrid(N);
  const step = waves[1] - waves[0];
  const cmf = cmfGrid(waves);
  const basis = haarBasis(N); // basis[k][i]
  const trainPatches = makePatches(waves, trainSeed, 24);
  const testPatches = makePatches(waves, testSeed, 48);

  const rows = [];
  for (const kind of ["cool", "neutral", "warm", "violet", "laser"]) {
    const S = normalizeY(makeSPD(waves, kind), cmf, step);
    const white0 = xyzOf(S, cmf, step, new Float64Array(N).fill(1)); // perfect diffuser
    const [x0, y0] = xyYOf(white0);
    const coefs = haarFull(S);

    // Impact of basis k on Lab: for white, and averaged over training patches.
    const Jw = labJacobian(white0, white0);
    const impactWhite = basis.map((psi) => {
      const dXYZ = xyzOf(psi, cmf, step);
      const dLab = Jw.map((r) => r[0] * dXYZ[0] + r[1] * dXYZ[1] + r[2] * dXYZ[2]);
      return Math.hypot(...dLab);
    });
    const impactPatch = new Float64Array(N);
    for (const R of trainPatches) {
      const xyzR = xyzOf(S, cmf, step, R);
      const J = labJacobian(xyzR, white0);
      for (let k = 0; k < N; k++) {
        const dXYZ = xyzOf(basis[k], cmf, step, R);
        const d = J[0][0] * dXYZ[0] + J[0][1] * dXYZ[1] + J[0][2] * dXYZ[2];
        const e = J[1][0] * dXYZ[0] + J[1][1] * dXYZ[1] + J[1][2] * dXYZ[2];
        const f = J[2][0] * dXYZ[0] + J[2][1] * dXYZ[1] + J[2][2] * dXYZ[2];
        impactPatch[k] += d * d + e * e + f * f;
      }
    }
    for (let k = 0; k < N; k++) impactPatch[k] = Math.sqrt(impactPatch[k] / trainPatches.length);

    const detailIdx = Array.from({ length: N - 1 }, (_, i) => i + 1);
    const by = (score) => [...detailIdx].sort((a, b) => score(b) - score(a));
    const rankings = {
      magnitude: by((k) => Math.abs(coefs[k])),
      contribW: by((k) => Math.abs(coefs[k]) * impactWhite[k]),
      contribP: by((k) => Math.abs(coefs[k]) * impactPatch[k]),
    };

    // Original test-patch Labs under the original SPD.
    const testLab0 = testPatches.map((R) => labOf(xyzOf(S, cmf, step, R), white0));
    const blueBand = waves.map((w, i) => (w >= 430 && w <= 475 ? i : -1)).filter((i) => i >= 0);
    const peak0 = Math.max(...blueBand.map((i) => S[i]));

    for (const K of Ks) {
      const recs = {};
      for (const [name, rank] of Object.entries(rankings)) recs[name] = keepTop(coefs, rank, K);
      recs.uniform = uniformReconstruct(S, K);
      for (const [method, rec] of Object.entries(recs)) {
        const t0 = performance.now();
        for (let r = 0; r < reps; r++) {
          if (method === "uniform") uniformReconstruct(S, K);
          else keepTop(coefs, rankings[method], K);
        }
        const ms = (performance.now() - t0) / reps;
        let negMin = 0, neg = 0, num = 0, den = 0;
        for (let i = 0; i < N; i++) {
          const e = rec[i] - S[i];
          num += e * e; den += S[i] * S[i];
          if (rec[i] < 0) { neg++; negMin = Math.min(negMin, rec[i]); }
        }
        const X = xyzOf(rec, cmf, step);
        const [x, y, Y] = xyYOf(X);
        const dEs = testPatches.map((R, pi) => deltaE00(labOf(xyzOf(rec, cmf, step, R), white0), testLab0[pi]));
        const peak = Math.max(...blueBand.map((i) => rec[i]));
        rows.push({
          spd: kind, method, K,
          relL2: Math.sqrt(num / den),
          whiteDx: x - x0, whiteDy: y - y0, whiteDxy: Math.hypot(x - x0, y - y0),
          relYError: (Y - 100) / 100,
          bluePeakRatio: peak / peak0,
          negCount: neg, negMinRel: negMin / peak0,
          dEmax: Math.max(...dEs), dEmean: dEs.reduce((a, b) => a + b, 0) / dEs.length,
          reconMs: ms,
        });
      }
    }
    rows.push({ spd: kind, method: "original", K: N, whiteXy: [x0, y0], CCTnote: "chromaticity recorded, CCT not used for equality" });
  }
  return { N, wavelengths: [waves[0], waves[N - 1]], stepNm: step, Ks, trainPatches: trainPatches.length, testPatches: testPatches.length, reps, rows };
}

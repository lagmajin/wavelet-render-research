// Experiment S -- spatio-temporal wavelet transform vs per-frame coding.
//
// An animated sequence is a 3D function f(x, y, t). Temporal coherence means
// that a 3D wavelet transform can concentrate the sequence into fewer
// coefficients than coding each frame independently. At an equal total
// coefficient budget K we compare:
//
//   per-frame : each frame gets K / T coefficients from its own 2D transform
//   3D        : the whole sequence keeps the K largest coefficients of the
//               3D (x, y, t) Haar transform
//
// The gain should shrink as the motion grows, since fast motion reduces the
// temporal correlation that the 3D transform exploits.

import { HAAR, dwt2, idwt2, rankDetails, composeKept } from "../src/wavelets.mjs";
import { mwtND, imwtND } from "../src/wavelets_nd.mjs";
import { sceneField } from "../src/fields.mjs";

const frac = (v) => v - Math.floor(v);

function sampleFrame(fn, N) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) img[r * N + c] = fn((c + 0.5) / N, (r + 0.5) / N);
  }
  return img;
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

export function runExpS({
  N = 128,
  T = 8,
  levels2 = 6,
  velocities = [0.005, 0.02],
  keeps = [64, 256, 1024, 4096],
  shears = [0, 0.5, 1],
} = {}) {
  const dims = [N, N, T];
  const rows = [];
  for (const v of velocities) {
    for (const shear of shears) {
    // Motion-compensated sampling: shear = 1 perfectly compensates the pan.
    const frames = [];
    for (let t = 0; t < T; t++) {
      frames.push(
        sampleFrame(
          (x, y) => sceneField(frac(x + (shear - 1) * v * t), frac(y + (shear - 1) * 0.6 * v * t)),
          N,
        ),
      );
    }

    // Per-frame 2D rankings (each frame gets K/T coefficients).
    const coefs2 = frames.map((img) => dwt2(img, N, levels2, HAAR.h));
    const ranked2 = coefs2.map((c) => rankDetails(c, N, levels2));

    // 3D transform of the whole sequence.
    const seq = new Float64Array(N * N * T);
    // Note: layout is (t, r, c) for dims [T? no] -- build explicitly with dims [N, N, T]
    for (let t = 0; t < T; t++) {
      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) seq[(r * N + c) * T + t] = frames[t][r * N + c];
      }
    }
    const coefs3 = mwtND(seq, dims, HAAR.h);
    const ranked3 = [...coefs3.keys()].sort((a, b) => Math.abs(coefs3[b]) - Math.abs(coefs3[a]));

    for (const K of keeps) {
      const perFrameK = Math.max(1, Math.round(K / T));
      let e2 = 0;
      for (let t = 0; t < T; t++) {
        const rec = idwt2(composeKept(coefs2[t], N, levels2, ranked2[t], perFrameK), N, levels2, HAAR.h);
        e2 += relError(frames[t], rec);
      }
      const perFrame = e2 / T;

      const kept3 = new Float64Array(coefs3.length);
      for (let k = 0; k < Math.min(K, ranked3.length); k++) kept3[ranked3[k]] = coefs3[ranked3[k]];
      const rec3 = imwtND(kept3, dims, HAAR.h);
      let e3 = 0;
      for (let t = 0; t < T; t++) {
        const frame = new Float64Array(N * N);
        for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) frame[r * N + c] = rec3[(r * N + c) * T + t];
        e3 += relError(frames[t], frame);
      }
      const spatioTemporal = e3 / T;

      rows.push({ velocity: v, shear, budget: K, perFrame, spatioTemporal, gain: perFrame / spatioTemporal });
    }
    }
  }
  return { N, T, keeps, shears, rows };
}

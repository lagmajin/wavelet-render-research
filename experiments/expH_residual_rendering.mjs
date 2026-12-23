// Experiment H -- Wavelet Residual Rendering.
//
// An animated sequence is rendered by reusing the wavelet coefficients of the
// previous frame and recomputing only the M largest coefficients of the
// frame-to-frame residual. Three modes are compared at the same number of
// recomputed coefficients per frame:
//
//   independent : M-term approximation of each frame from scratch
//   anchored    : previous *true* frame + significant residual coefficients
//   recursive   : previous *reconstruction* + significant residual coefficients
//                 (the realistic decoder-side setting; errors can drift)
//
// Slow motion should make the residual sparse (most of the change is a small
// displacement), fast motion or a cut should destroy the advantage.

import { HAAR, D4, dwt2, idwt2, rankDetails, approxMask } from "../src/wavelets.mjs";
import { sceneField } from "../src/fields.mjs";

const frac = (v) => v - Math.floor(v);

export const FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0];

function relError(a, b) {
  let err2 = 0;
  let ref2 = 0;
  for (let i = 0; i < a.length; i++) {
    err2 += (a[i] - b[i]) ** 2;
    ref2 += a[i] * a[i];
  }
  return Math.sqrt(err2 / ref2);
}

function sampleFrame(vx, vy, t, N) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N;
      const y = (r + 0.5) / N;
      img[r * N + c] = sceneField(frac(x - vx * t), frac(y - vy * t));
    }
  }
  return img;
}

// Coefficient mix: approximation from the current frame, details from `prev`,
// and the M largest residual details recomputed from the current frame.
function mixCoefs(curr, prev, ranked, M, mask) {
  const out = Float64Array.from(curr);
  for (let i = 0; i < out.length; i++) if (!mask[i]) out[i] = prev[i];
  const k = Math.min(M, ranked.length);
  for (let j = 0; j < k; j++) out[ranked[j].i] = curr[ranked[j].i];
  return out;
}

export function runExpH({
  N = 128,
  levels = 6,
  frames = 8,
  velocities = [0.005, 0.02],
  fractions = FRACTIONS,
} = {}) {
  const K = N >> levels;
  const totalDetails = N * N - K * K;
  const rows = [];

  for (const v of velocities) {
    const motion = [];
    for (let t = 0; t < frames; t++) motion.push(sampleFrame(v, 0.6 * v, t, N));

    for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = motion.map((img) => dwt2(img, N, levels, bank.h));
      const mask = approxMask(N, levels);

      const independent = [];
      const anchored = [];
      const recursive = [];
      for (const p of fractions) {
        const M = Math.round(p * totalDetails);

        let eInd = 0;
        for (let t = 0; t < frames; t++) {
          const ranked = rankDetails(coefs[t], N, levels);
          const rec = idwt2(mixCoefs(coefs[t], new Float64Array(N * N), ranked, M, mask), N, levels, bank.h);
          eInd += relError(motion[t], rec);
        }
        independent.push(eInd / frames);

        let eAnch = 0;
        let eRec = 0;
        let prevCoefs = coefs[0];
        for (let t = 1; t < frames; t++) {
          const d = Float64Array.from(coefs[t], (c, i) => c - coefs[t - 1][i]);
          const rankedAnch = rankDetails(d, N, levels);
          eAnch += relError(motion[t], idwt2(mixCoefs(coefs[t], coefs[t - 1], rankedAnch, M, mask), N, levels, bank.h));

          const dRec = Float64Array.from(coefs[t], (c, i) => c - prevCoefs[i]);
          const rankedRec = rankDetails(dRec, N, levels);
          const mixed = mixCoefs(coefs[t], prevCoefs, rankedRec, M, mask);
          eRec += relError(motion[t], idwt2(mixed, N, levels, bank.h));
          prevCoefs = mixed;
        }
        anchored.push(eAnch / (frames - 1));
        recursive.push(eRec / (frames - 1));
      }

      rows.push({ velocity: v, bank: bankName, frames, fractions, independent, anchored, recursive });
    }
  }

  return { N, levels, frames, fractions, rows };
}

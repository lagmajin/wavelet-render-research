// Experiment M -- Wavelet x Temporal Coherence.
//
// Distinct from experiment H (which reuses *values* through the frame-to-frame
// residual): here we study the temporal coherence of the significant
// coefficient *support* and what reusing it costs.
//
// For each frame we rank detail coefficients and take the top-M set S_t.
// Three schemes at the same budget M are compared:
//   independent : M-term approximation of every frame from scratch
//   mask        : reuse the values of coefficients in S_{t-1}, recompute only
//                 the newly significant ones (S_t \ S_{t-1}), drop the rest
//   residual    : recompute the M largest frame-to-frame residual coefficients
//                 (the scheme of experiment H, for reference)
//
// Measurements: Jaccard overlap of consecutive supports, fraction of new
// coefficients (the recomputation actually saved), and the image error.

import { HAAR, D4, dwt2, idwt2, rankDetails, approxMask } from "../src/wavelets.mjs";
import { sceneField } from "../src/fields.mjs";

const frac = (v) => v - Math.floor(v);

function sampleFrame(vx, vy, t, N) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      img[r * N + c] = sceneField(frac((c + 0.5) / N - vx * t), frac((r + 0.5) / N - vy * t));
    }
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

export function runExpM({
  N = 128,
  levels = 6,
  frames = 8,
  velocities = [0.005, 0.02],
  fractions = [0.02, 0.05, 0.1, 0.25],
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
      const rankings = coefs.map((c) => rankDetails(c, N, levels));

      for (const p of fractions) {
        const M = Math.round(p * totalDetails);

        // ---- independent baseline ----
        let eInd = 0;
        for (let t = 0; t < frames; t++) {
          const rec = idwt2(
            (() => {
              const out = new Float64Array(N * N);
              for (let i = 0; i < out.length; i++) if (mask[i]) out[i] = coefs[t][i];
              for (let j = 0; j < M; j++) out[rankings[t][j].i] = coefs[t][rankings[t][j].i];
              return out;
            })(),
            N,
            levels,
            bank.h,
          );
          eInd += relError(motion[t], rec);
        }
        eInd /= frames;

        // ---- mask reuse ----
        let prevSet = new Uint8Array(N * N);
        const carried = new Float64Array(N * N);
        let eMask = 0;
        let jaccardSum = 0;
        let newFractionSum = 0;
        for (let t = 0; t < frames; t++) {
          const set = new Uint8Array(N * N);
          for (let j = 0; j < M; j++) set[rankings[t][j].i] = 1;
          const mix = new Float64Array(N * N);
          for (let i = 0; i < mix.length; i++) if (mask[i]) mix[i] = coefs[t][i];
          let newCount = 0;
          for (let i = 0; i < mix.length; i++) {
            if (!set[i]) continue;
            if (prevSet[i]) {
              mix[i] = carried[i];
            } else {
              mix[i] = coefs[t][i];
              newCount++;
            }
          }
          for (let i = 0; i < mix.length; i++) if (set[i]) carried[i] = mix[i];
          eMask += relError(motion[t], idwt2(mix, N, levels, bank.h));
          if (t > 0) {
            let inter = 0;
            for (let i = 0; i < set.length; i++) if (set[i] && prevSet[i]) inter++;
            jaccardSum += inter / (2 * M - inter);
            newFractionSum += newCount / M;
          }
          prevSet = set;
        }
        eMask /= frames;
        jaccardSum /= frames - 1;
        newFractionSum /= frames - 1;

        // ---- residual reuse (experiment H scheme, anchored) ----
        let eRes = 0;
        for (let t = 1; t < frames; t++) {
          const d = Float64Array.from(coefs[t], (c, i) => c - coefs[t - 1][i]);
          const ranked = rankDetails(d, N, levels);
          const mix = Float64Array.from(coefs[t]);
          for (let i = 0; i < mix.length; i++) if (!mask[i]) mix[i] = coefs[t - 1][i];
          for (let j = 0; j < M; j++) mix[ranked[j].i] = coefs[t][ranked[j].i];
          eRes += relError(motion[t], idwt2(mix, N, levels, bank.h));
        }
        eRes /= frames - 1;

        // ---- mask reuse with periodic value refresh ----
        const refreshed = [1, 2, 4, 8].map((k) => {
          let prevSetR = new Uint8Array(N * N);
          const carriedR = new Float64Array(N * N);
          let err = 0;
          let recomputed = 0;
          for (let t = 0; t < frames; t++) {
            const set = new Uint8Array(N * N);
            for (let j = 0; j < M; j++) set[rankings[t][j].i] = 1;
            const mix = new Float64Array(N * N);
            for (let i = 0; i < mix.length; i++) if (mask[i]) mix[i] = coefs[t][i];
            const refresh = t > 0 && t % k === 0;
            for (let i = 0; i < mix.length; i++) {
              if (!set[i]) continue;
              if (prevSetR[i] && !refresh) {
                mix[i] = carriedR[i];
              } else {
                mix[i] = coefs[t][i];
                recomputed++;
              }
            }
            for (let i = 0; i < mix.length; i++) if (set[i]) carriedR[i] = mix[i];
            err += relError(motion[t], idwt2(mix, N, levels, bank.h));
            prevSetR = set;
          }
          return { interval: k, error: err / frames, meanRecomputed: recomputed / frames };
        });

        rows.push({
          velocity: v,
          bank: bankName,
          fraction: p,
          keptCoefficients: M + K * K,
          jaccard: jaccardSum,
          newFraction: newFractionSum,
          independent: eInd,
          mask: eMask,
          residual: eRes,
          refreshed,
        });
      }
    }
  }

  return { N, levels, frames, fractions, rows };
}

// Experiment AM -- spatial G-buffer (cross/joint bilateral) denoising of MC
// ray-traced shading, compared on the same synthetic proxy as the wavelet
// guided reconstruction (expAI) and its noise sweep (expAJ).
//
// expAE/expAI/expAJ denoise with wavelet shrinkage. Production and
// interactive ray-tracing denoisers instead descend from edge-preserving
// SPATIAL filters: the cross/joint bilateral filters noisy radiance with a
// spatial Gaussian times a range Gaussian on a noise-free auxiliary buffer
// (albedo / depth / normal G-buffer), smoothing MC noise within geometric /
// texture regions without bleeding across their edges. This module is the
// non-wavelet baseline on the identical albedo*lighting + uniform-noise proxy
// (same deterministic seed/sigma as expAI), so its PSNR is directly
// comparable to expAI's radiance-only VisuShrink and guide-protected wavelet
// numbers. It is an indicative fixed-radius spatial filter, not a tuned
// production denoiser (no separable/approximation acceleration beyond a
// small window, no depth/normal, no temporal accumulation).
//
// Read-only, deterministic, no file writes. Self-prints when run directly.
// Reproduce: node experiments/expAM_cross_bilateral.mjs

import { FIELDS } from "../src/fields.mjs";
import { runExpAI } from "./expAI_guided_recon.mjs";

const f2 = (v) => Number(v).toFixed(2);

// --- proxy builders, kept byte-identical to expAI (same seed/sigma) so the
//     noisy image and guide match the wavelet PSNRs returned by runExpAI. ---
function addNoise(img, sigma, seed = 1) {
  const P = img.length;
  let s = seed >>> 0;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
  const out = new Float64Array(P);
  for (let i = 0; i < P; i++) out[i] = img[i] + sigma * rnd();
  return out;
}

function buildAlbedo(N) {
  const A = new Float64Array(N * N);
  const set = (r0, r1, c0, c1, v) => {
    for (let r = Math.max(0, Math.floor(r0 * N)); r < Math.min(N, Math.ceil(r1 * N)); r++) {
      for (let c = Math.max(0, Math.floor(c0 * N)); c < Math.min(N, Math.ceil(c1 * N)); c++) {
        A[r * N + c] = v;
      }
    }
  };
  for (let i = 0; i < N * N; i++) A[i] = 0.55;
  set(0.15, 0.45, 0.18, 0.55, 0.18);
  set(0.55, 0.86, 0.30, 0.78, 0.88);
  const cy = 0.32, cx = 0.74, rad = 0.11;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const y = (r + 0.5) / N, x = (c + 0.5) / N;
      if ((y - cy) ** 2 + (x - cx) ** 2 < rad * rad) A[r * N + c] = 0.92;
    }
  }
  return A;
}

function buildLighting(N) {
  const f = FIELDS.smooth ? FIELDS.smooth.fn : Object.values(FIELDS)[0].fn;
  const tmp = new Float64Array(N * N);
  let lo = Infinity, hi = -Infinity;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const v = f((c + 0.5) / N, (r + 0.5) / N);
      tmp[r * N + c] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = hi - lo || 1;
  const L = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) L[i] = 0.45 + 0.55 * ((tmp[i] - lo) / span);
  return L;
}

function psnr(recon, ref, P) {
  let err = 0, en = 0;
  for (let i = 0; i < P; i++) {
    err += (recon[i] - ref[i]) ** 2;
    en += ref[i] ** 2;
  }
  return 10 * Math.log10(en / err);
}

// Cross / joint bilateral: filter noisy radiance Rn with spatial Gaussian
// times a range Gaussian on the noise-free guide G (albedo). Edge-avoiding:
// within a G-buffer region guide differences are ~0 so noise is smoothed;
// across an albedo/geometric edge the range weight vanishes.
function crossBilateral(Rn, G, N, { radius = 4, sigmaS = 2.0, sigmaR = 0.08 } = {}) {
  const P = N * N;
  const out = new Float64Array(P);
  const twoSS = 2 * sigmaS * sigmaS;
  const twoRS = 2 * sigmaR * sigmaR;
  // spatial kernel offsets + weights (independent of pixel/guide)
  const taps = [];
  for (let dr = -radius; dr <= radius; dr++) {
    for (let dc = -radius; dc <= radius; dc++) {
      const ws = Math.exp(-(dr * dr + dc * dc) / twoSS);
      taps.push({ dr, dc, ws });
    }
  }
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      const gi = G[i];
      let acc = 0, wsum = 0;
      for (const t of taps) {
        let rr = r + t.dr, cc = c + t.dc;
        if (rr < 0) rr = 0; else if (rr >= N) rr = N - 1;
        if (cc < 0) cc = 0; else if (cc >= N) cc = N - 1;
        const j = rr * N + cc;
        const gd = gi - G[j];
        const wr = Math.exp(-(gd * gd) / twoRS);
        const w = t.ws * wr;
        acc += w * Rn[j];
        wsum += w;
      }
      out[i] = wsum > 0 ? acc / wsum : Rn[i];
    }
  }
  return out;
}

export function runExpAM({ N = 256, levels = 6, sigma = 0.08, seed = 1 } = {}) {
  const A = buildAlbedo(N);
  const L = buildLighting(N);
  const P = N * N;
  const R = new Float64Array(P);
  for (let i = 0; i < P; i++) R[i] = A[i] * L[i];
  const Rn = addNoise(R, sigma, seed);
  const G = A;

  const bil = crossBilateral(Rn, G, N);
  const bilateralPsnr = psnr(bil, R, P);
  const noisyPsnr = psnr(Rn, R, P);

  // Wavelet reference PSNRs on the identical proxy (expAI, same seed/sigma).
  const wave = runExpAI({ N, levels, sigma, seed });
  const wavelet = {};
  for (const x of wave.rows) {
    wavelet[x.bank] = {
      noisy: x.noisyPsnr,
      radianceOnly: x.radianceOnlyPsnr,
      guided: x.guidedPsnr,
      guidedWrong: x.guidedWrongPsnr,
    };
  }

  return {
    N, levels, sigma,
    noisyPsnr,
    bilateralPsnr,
    wavelet,
    bilateralParams: { radius: 4, sigmaS: 2.0, sigmaR: 0.08 },
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAM();
  console.log("$ node experiments/expAM_cross_bilateral.mjs   (read-only spatial G-buffer denoise; no external ray tracer)");
  console.log("# Cross/joint bilateral on albedo*smoothLighting + uniform MC noise, guide=noise-free albedo G-buffer.");
  console.log(`# N=${r.N} sigma=${r.sigma} params radius=${r.bilateralParams.radius} sigmaS=${r.bilateralParams.sigmaS} sigmaR=${r.bilateralParams.sigmaR}. PSNR dB vs clean R.`);
  console.log("method psnr note");
  console.log(`noisyInput ${f2(r.noisyPsnr)} (MC estimate, no denoise)`);
  console.log(`crossBilateral ${f2(r.bilateralPsnr)} (spatial G-buffer edge-preserving filter)`);
  for (const b of ["haar", "d4"]) {
    const w = r.wavelet[b];
    if (!w) continue;
    console.log(`wavelet_radOnly_${b} ${f2(w.radianceOnly)} (expAI VisuShrink-style detail shrink, no guide)`);
    console.log(`wavelet_guided_${b} ${f2(w.guided)} (expAI G-buffer edge-protected joint shrink)`);
  }
  console.log("# expAM done. Spatial cross-bilateral is the classic G-buffer edge-avoiding baseline for ray-tracing MC denoising; compare to wavelet-domain guided reconstruction on the identical proxy.");
}

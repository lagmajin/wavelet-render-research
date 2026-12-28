// Experiment AI -- G-buffer / feature-guided wavelet reconstruction for
// Monte-Carlo ray-tracing denoising (synthetic proxy, no external ray tracer).
//
// Ray-tracing denoisers reconstruct noisy MC radiance using noise-free
// auxiliary (G-buffer) signals such as albedo/depth/normals, which locate
// geometric/texture edges independently of the radiance samples. expAE only
// did guide-free VisuShrink denoising; this probes the guided case with the
// same proven 2D wavelet primitives and a deterministic synthetic proxy:
//
//   A  : piecewise-constant albedo / geometric G-buffer guide (sharp regions,
//        NO noise) -- an independent auxiliary signal, not derived from the
//        noisy radiance.
//   L  : smooth low-frequency illumination (indirect + a broad shadow); all
//        sharp shading edges come from A, matching albedo x irradiance models.
//   R  = A * L            : clean ray-traced shading proxy.
//   Rn = R + MC noise     : noisy Monte-Carlo radiance estimate.
//   G  = A                : noise-free albedo G-buffer guide.
//
// Methods (Haar/D4, same dyadic DWT; LL approximation kept from the noisy
// transform for every method -- no clean-signal oracle):
//   noisy        : Rn directly.
//   radianceOnly : VisuShrink-style universal soft threshold on detail coefs
//                 of Rn (expAE rule), LL untouched.
//   guided       : same threshold on smooth regions, but radiance detail
//                 coefficients supported by a guide edge (large |DWT(G)|) are
//                 preserved -- joint / cross edge-protected shrinkage.
//   guidedWrong  : identical guided rule with the guide cyclically shifted, so
//                 its edge energy is the same but misaligned with radiance
//                 edges. Ablation: only correctly-aligned guide edges should
//                 help, guarding against an oracle/circular score.
//
// Read-only, deterministic (expAE LCG noise), no file writes. Self-prints.
// Reproduce: node experiments/expAI_guided_recon.mjs

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

const f2 = (v) => Number(v).toFixed(2);

// expAE deterministic uniform MC-noise model.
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

// Piecewise-constant albedo / geometric G-buffer proxy: background plus a
// few axis-aligned regions with distinct albedo (simple Cornell/geometry-like).
function buildAlbedo(N) {
  const A = new Float64Array(N * N);
  const set = (r0, r1, c0, c1, v) => {
    for (let r = Math.max(0, Math.floor(r0 * N)); r < Math.min(N, Math.ceil(r1 * N)); r++) {
      for (let c = Math.max(0, Math.floor(c0 * N)); c < Math.min(N, Math.ceil(c1 * N)); c++) {
        A[r * N + c] = v;
      }
    }
  };
  for (let i = 0; i < N * N; i++) A[i] = 0.55; // mid albedo background
  set(0.15, 0.45, 0.18, 0.55, 0.18); // dark rectangle
  set(0.55, 0.86, 0.30, 0.78, 0.88); // light rectangle
  // bright disk
  const cy = 0.32, cx = 0.74, rad = 0.11;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const y = (r + 0.5) / N, x = (c + 0.5) / N;
      if ((y - cy) ** 2 + (x - cx) ** 2 < rad * rad) A[r * N + c] = 0.92;
    }
  }
  return A;
}

// Smooth positive illumination from an existing smooth radiance-like field,
// mapped to a narrow positive range so R = A*L stays a plausible shading image.
function buildLighting(N) {
  const f = FIELDS.smooth ? FIELDS.smooth.fn : Object.values(FIELDS)[0].fn;
  const L = new Float64Array(N * N);
  let lo = Infinity, hi = -Infinity;
  const tmp = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const v = f((c + 0.5) / N, (r + 0.5) / N);
      tmp[r * N + c] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = hi - lo || 1;
  for (let i = 0; i < N * N; i++) {
    const t = (tmp[i] - lo) / span; // 0..1 smooth
    L[i] = 0.45 + 0.55 * t; // positive, low-frequency only
  }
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

// Cyclic image shift by (dr, dc) in cells (wrap), used for the wrong-guide ablation.
function shifted(img, N, dr, dc) {
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const sr = (r + dr + N) % N;
      const sc = (c + dc + N) % N;
      out[r * N + c] = img[sr * N + sc];
    }
  }
  return out;
}

// Detail-index predicate: everything outside the top-left LL (approx) block.
function detailMask(N, levels) {
  const dc = N >> levels;
  const mask = new Uint8Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      if (!(r < dc && c < dc)) mask[r * N + c] = 1;
    }
  }
  return mask;
}

function softShrink(v, thr) {
  if (Math.abs(v) <= thr) return 0;
  return Math.sign(v) * (Math.abs(v) - thr);
}

// Guided / radiance-only wavelet reconstruction.
//   cRn : DWT of noisy radiance
//   cG  : DWT of guide (albedo), or null for radiance-only
//   sigma: noise std (VisuShrink universal threshold)
function reconstruct(cRn, cG, N, levels, bank, sigma, guideRel = 0.05) {
  const P = N * N;
  const isDetail = detailMask(N, levels);
  const T = sigma * Math.sqrt(2 * Math.log(P)); // universal VisuShrink threshold
  const out = new Float64Array(cRn); // LL kept from noisy transform (no oracle)

  let guideEdge = null;
  let Tg = 0;
  if (cG) {
    let maxG = 0;
    for (let i = 0; i < P; i++) if (isDetail[i]) { const a = Math.abs(cG[i]); if (a > maxG) maxG = a; }
    Tg = guideRel * maxG; // noise-free piecewise guide: bimodal detail (0 interior, large at edges)
    guideEdge = new Uint8Array(P);
    for (let i = 0; i < P; i++) if (isDetail[i] && Math.abs(cG[i]) > Tg) guideEdge[i] = 1;
  }

  let protectedCount = 0;
  for (let i = 0; i < P; i++) {
    if (!isDetail[i]) continue; // leave LL approximation untouched
    const v = cRn[i];
    if (guideEdge && guideEdge[i]) {
      out[i] = v; // G-buffer edge support: preserve radiance edge coefficient
      protectedCount++;
    } else {
      out[i] = softShrink(v, T); // smooth-region VisuShrink (joint for guided, global for radiance-only)
    }
  }
  const img = idwt2(out, N, levels, bank.h);
  return { img, protectedCount, T, Tg };
}

export function runExpAI({ N = 256, levels = 6, sigma = 0.08, seed = 1 } = {}) {
  const A = buildAlbedo(N);
  const L = buildLighting(N);
  const P = N * N;
  const R = new Float64Array(P);
  for (let i = 0; i < P; i++) R[i] = A[i] * L[i];
  const Rn = addNoise(R, sigma, seed);
  const Gwrong = shifted(A, N, N >> 2, N >> 2); // misaligned guide ablation

  const rows = [];
  for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
    const cRn = dwt2(Rn, N, levels, bank.h);
    const cG = dwt2(A, N, levels, bank.h);
    const cGw = dwt2(Gwrong, N, levels, bank.h);

    const rad = reconstruct(cRn, null, N, levels, bank, sigma);
    const gui = reconstruct(cRn, cG, N, levels, bank, sigma);
    const wrong = reconstruct(cRn, cGw, N, levels, bank, sigma);

    rows.push({
      bank: bname,
      sigma,
      noisyPsnr: psnr(Rn, R, P),
      radianceOnlyPsnr: psnr(rad.img, R, P),
      guidedPsnr: psnr(gui.img, R, P),
      guidedWrongPsnr: psnr(wrong.img, R, P),
      protectedCoefs: gui.protectedCount,
      wrongProtectedCoefs: wrong.protectedCount,
      T: rad.T,
      Tg: gui.Tg,
    });
  }
  return { N, levels, sigma, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAI();
  console.log("$ node experiments/expAI_guided_recon.mjs   (read-only synthetic G-buffer proxy; no external ray tracer)");
  console.log("# G-buffer/albedo-guided vs radiance-only wavelet MC denoising (issue ray-tracing reconstruction).");
  console.log("# R=albedo*smoothLighting, Rn=R+uniform MC noise, G=noise-free albedo; guided protects guide-edge detail, VisuShrink elsewhere; guidedWrong shifts G by N/4.");
  console.log(`# N=${r.N} levels=${r.levels} sigma=${r.sigma} banks=haar/d4. PSNR dB vs clean R; higher is better.`);
  console.log("bank noisy radianceOnly guided guidedWrong protectedCoefs wrongProtected");
  for (const x of r.rows) {
    console.log(
      `${x.bank} noisy=${f2(x.noisyPsnr)} radOnly=${f2(x.radianceOnlyPsnr)} ` +
      `guided=${f2(x.guidedPsnr)} wrongGuide=${f2(x.guidedWrongPsnr)} ` +
      `prot=${x.protectedCoefs} wrongProt=${x.wrongProtectedCoefs}`
    );
  }
  console.log("# expAI done. Expect guided(correct edges) > radiance-only; misaligned wrong guide should not help (ablation). Proxy only, not a production denoiser.");
}

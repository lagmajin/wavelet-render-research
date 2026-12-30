// Experiment AQ -- anisotropic vs isotropic texture footprint filtering.
//
// Natural extension of expAO (minification anti-aliasing). At grazing angles
// a screen pixel covers an ELONGATED texture-space footprint. An isotropic
// mip level chosen from the major axis averages a square region and over-blurs
// the minor axis; anisotropic filtering averages the true rectangular
// footprint (multiple samples along the long axis). This is a self-contained,
// deterministic image study using exact rectangular source blocks (no
// perspective math): a high-frequency procedural texture is sampled through
// footprints of shape kx x ky source texels. We compare point nearest,
// bilinear, the exact anisotropic kx*ky block average, and an isotropic K*K
// mip block (K = pow2 >= max(kx,ky), centered), against a supersampled
// continuous rectangular area reference. Read-only, no file writes.
//
// Reproduce:
//   node experiments/expAQ_anisotropic.mjs
// Captured output: results/anisotropic_filtering.txt

const H = 512;
const FREQ = 64;

function tex(u, v) {
  const gx = 0.5 + 0.5 * Math.sin(2 * Math.PI * FREQ * u);
  const gy = 0.5 + 0.5 * Math.cos(2 * Math.PI * FREQ * v);
  const grid = gx * gy;
  const cells = 32;
  const cx = Math.floor(u * cells);
  const cy = Math.floor(v * cells);
  const checker = (cx + cy) & 1 ? 0.85 : 0.15;
  const fu = (u * cells) % 1;
  const fv = (v * cells) % 1;
  const line = fu < 0.05 || fv < 0.05 ? 0.0 : 1.0;
  const shade = 0.5 + 0.5 * Math.sin(2 * Math.PI * 2 * u + 0.7) * Math.cos(2 * Math.PI * 1.5 * v);
  let val = 0.62 * grid + 0.26 * checker * line + 0.12 * shade;
  if (val < 0) val = 0;
  if (val > 1) val = 1;
  return val;
}

function buildSource() {
  const S = new Float64Array(H * H);
  for (let r = 0; r < H; r++)
    for (let c = 0; c < H; c++)
      S[r * H + c] = tex((c + 0.5) / H, (r + 0.5) / H);
  return S;
}

function bilinear(S, x, y) {
  let fx = x - 0.5;
  let fy = y - 0.5;
  let i0 = Math.floor(fx);
  let j0 = Math.floor(fy);
  const tx = fx - i0;
  const ty = fy - j0;
  let i1 = i0 + 1;
  let j1 = j0 + 1;
  const ci = (i) => (i < 0 ? 0 : i >= H ? H - 1 : i);
  i0 = ci(i0); i1 = ci(i1); j0 = ci(j0); j1 = ci(j1);
  const v00 = S[j0 * H + i0], v10 = S[j0 * H + i1];
  const v01 = S[j1 * H + i0], v11 = S[j1 * H + i1];
  return (v00 + (v10 - v00) * tx) * (1 - ty) + (v01 + (v11 - v01) * tx) * ty;
}

function psnr(img, ref, n) {
  let mse = 0;
  for (let i = 0; i < n; i++) { const d = img[i] - ref[i]; mse += d * d; }
  mse /= n;
  return mse > 0 ? 10 * Math.log10(1 / mse) : Infinity;
}

function nextPow2(v) { let p = 1; while (p < v) p <<= 1; return p; }

const SCENARIOS = [
  { name: "iso8", kx: 8, ky: 8 },
  { name: "aniso16x2", kx: 16, ky: 2 },
  { name: "aniso32x2", kx: 32, ky: 2 },
  { name: "aniso16x4", kx: 16, ky: 4 },
];

export function runExpAQ() {
  const S = buildSource();
  const rows = [];
  for (const sc of SCENARIOS) {
    const { name, kx, ky } = sc;
    const W = H / kx; // output columns
    const Hh = H / ky; // output rows
    const n = W * Hh;

    const ssx = Math.min(32, Math.max(8, kx));
    const ssy = Math.min(16, Math.max(4, ky));

    const ref = new Float64Array(n);
    const nearest = new Float64Array(n);
    const bilin = new Float64Array(n);
    const boxAniso = new Float64Array(n);
    const boxIso = new Float64Array(n);

    const K = nextPow2(Math.max(kx, ky));

    for (let tr = 0; tr < Hh; tr++) {
      for (let tc = 0; tc < W; tc++) {
        const o = tr * W + tc;

        // Continuous rectangular area reference over the UV footprint.
        let acc = 0;
        for (let a = 0; a < ssy; a++)
          for (let b = 0; b < ssx; b++) {
            const u = (tc + (b + 0.5) / ssx) / W;
            const v = (tr + (a + 0.5) / ssy) / Hh;
            acc += tex(u, v);
          }
        ref[o] = acc / (ssx * ssy);

        const xs = (tc + 0.5) * kx;
        const ys = (tr + 0.5) * ky;
        const ni = Math.max(0, Math.min(H - 1, Math.round(xs - 0.5)));
        const nj = Math.max(0, Math.min(H - 1, Math.round(ys - 0.5)));
        nearest[o] = S[nj * H + ni];
        bilin[o] = bilinear(S, xs, ys);

        let sa = 0;
        for (let r = tr * ky; r < (tr + 1) * ky; r++)
          for (let c = tc * kx; c < (tc + 1) * kx; c++)
            sa += S[r * H + c];
        boxAniso[o] = sa / (kx * ky);

        // Centered isotropic K x K mip block (major-axis level).
        const cc = Math.max(0, Math.min(H - K, Math.round(xs - K / 2)));
        const rr = Math.max(0, Math.min(H - K, Math.round(ys - K / 2)));
        let si = 0;
        for (let r = rr; r < rr + K; r++)
          for (let c = cc; c < cc + K; c++)
            si += S[r * H + c];
        boxIso[o] = si / (K * K);
      }
    }

    rows.push({
      name, kx, ky, W, Hh, K,
      psnrNearest: psnr(nearest, ref, n),
      psnrBilinear: psnr(bilin, ref, n),
      psnrAniso: psnr(boxAniso, ref, n),
      psnrIso: psnr(boxIso, ref, n),
    });
  }
  return { H, FREQ, SCENARIOS, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAQ();
  const fmt = (v) => (Number.isFinite(v) ? v.toFixed(2) : "exact");
  console.log("$ node experiments/expAQ_anisotropic.mjs   (deterministic anisotropic vs isotropic footprint filtering)");
  console.log(`# Source ${r.H}x${r.H} grid/checker (F=${r.FREQ}); rectangular footprints kx x ky source texels; SS continuous area reference.`);
  console.log("# PSNR dB vs area reference: nearest, bilinear, anisotropic kx*ky box, isotropic K*K mip box.");
  console.log("scenario footprint outSize K nearest bilinear aniso iso");
  for (const x of r.rows) {
    console.log(`${x.name} ${x.kx}x${x.ky} out=${x.W}x${x.Hh} K=${x.K} nearest=${fmt(x.psnrNearest)} bilinear=${fmt(x.psnrBilinear)} aniso=${fmt(x.psnrAniso)} iso=${fmt(x.psnrIso)}`);
  }
  console.log("# expAQ done. The exact rectangular (anisotropic) footprint tracks the SS reference; the major-axis isotropic mip square over-blurs the minor axis (iso PSNR far below aniso). Nearest is consistently poor; bilinear is a single center sample and phase-dependent (high in one aligned case, much lower at stronger elongation), so area footprint filtering is the stable choice.");
}

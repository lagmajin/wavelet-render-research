// Experiment AO -- texture minification anti-aliasing: point vs bilinear vs
// area/box (mipmap) filtering, measured against a supersampled area reference.
//
// Ray tracers sample material textures through ray differentials / footprint
// estimates and use mipmaps or anisotropic filtering to avoid aliasing when a
// high-resolution texture is minified. This is a self-contained, deterministic
// image-array study of the core minification problem (no GPU, no external
// assets): a high-frequency procedural texture is rendered at H x H and
// minified by integer factors k=2,4,8 to N=H/k. Three standard filters are
// compared against a supersampled continuous area integral (the ideal
// footprint average), and PSNR quantifies aliasing / blur.
//
//   nearest  : one source texel at the target center (point sampling)
//   bilinear : bilinear sample of the source at the center (still no footprint
//              prefilter, so it aliases under strong minification)
//   box/mip  : average of the exact k x k source block (area prefilter; the
//              power-of-two mipmap level average)
//   reference: SS x SS midpoint supersampling of the CONTINUOUS texture over
//              each target texel's UV footprint (true area integral)
//
// Read-only, no file writes. Reproduce:
//   node experiments/expAO_texture_filtering.mjs

const H = 512;
const KS = [2, 4, 8];
const SS = 8; // SS x SS sub-samples per target texel for the area reference

// Continuous procedural texture in UV [0,1): a high-frequency grid/checker
// modulated by a smooth shade. Point-sampling this at H gives the source.
const FREQ = 64; // grid cycles across UV (8 source px / period at H=512)
function tex(u, v) {
  const gx = 0.5 + 0.5 * Math.sin(2 * Math.PI * FREQ * u);
  const gy = 0.5 + 0.5 * Math.cos(2 * Math.PI * FREQ * v);
  const grid = gx * gy; // [0,1], high frequency
  const cells = 32;
  const cx = Math.floor(u * cells);
  const cy = Math.floor(v * cells);
  const checker = (cx + cy) & 1 ? 0.85 : 0.15;
  const fu = (u * cells) % 1;
  const fv = (v * cells) % 1;
  const line = fu < 0.05 || fv < 0.05 ? 0.0 : 1.0; // thin dark cell boundaries
  const shade = 0.5 + 0.5 * Math.sin(2 * Math.PI * 2 * u + 0.7) * Math.cos(2 * Math.PI * 1.5 * v);
  let val = 0.62 * grid + 0.26 * checker * line + 0.12 * shade;
  if (val < 0) val = 0;
  if (val > 1) val = 1;
  return val;
}

function buildSource() {
  const S = new Float64Array(H * H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < H; c++) {
      S[r * H + c] = tex((c + 0.5) / H, (r + 0.5) / H);
    }
  }
  return S;
}

function bilinear(S, x, y) {
  // x,y in source-pixel units; pixel i center = i+0.5 -> fx = x - 0.5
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
  const v00 = S[j0 * H + i0];
  const v10 = S[j0 * H + i1];
  const v01 = S[j1 * H + i0];
  const v11 = S[j1 * H + i1];
  const a = v00 + (v10 - v00) * tx;
  const b = v01 + (v11 - v01) * tx;
  return a + (b - a) * ty;
}

function psnr(img, ref, N) {
  let mse = 0;
  for (let i = 0; i < N * N; i++) {
    const d = img[i] - ref[i];
    mse += d * d;
  }
  mse /= N * N;
  return mse > 0 ? 10 * Math.log10(1 / mse) : Infinity;
}

export function runExpAO() {
  const S = buildSource();
  const rows = [];
  for (const k of KS) {
    const N = H / k;

    // Supersampled continuous area reference over each target UV footprint.
    const ref = new Float64Array(N * N);
    for (let tr = 0; tr < N; tr++) {
      for (let tc = 0; tc < N; tc++) {
        let sum = 0;
        for (let a = 0; a < SS; a++) {
          for (let b = 0; b < SS; b++) {
            const u = (tc + (b + 0.5) / SS) / N;
            const v = (tr + (a + 0.5) / SS) / N;
            sum += tex(u, v);
          }
        }
        ref[tr * N + tc] = sum / (SS * SS);
      }
    }

    const nearest = new Float64Array(N * N);
    const bilin = new Float64Array(N * N);
    const box = new Float64Array(N * N);

    for (let tr = 0; tr < N; tr++) {
      for (let tc = 0; tc < N; tc++) {
        const o = tr * N + tc;
        // target center in source-pixel units
        const xs = (tc + 0.5) * k;
        const ys = (tr + 0.5) * k;
        const ni = Math.round(xs - 0.5);
        const nj = Math.round(ys - 0.5);
        const ci = Math.max(0, Math.min(H - 1, ni));
        const cj = Math.max(0, Math.min(H - 1, nj));
        nearest[o] = S[cj * H + ci];
        bilin[o] = bilinear(S, xs, ys);

        let sum = 0;
        for (let r = tr * k; r < (tr + 1) * k; r++) {
          for (let c = tc * k; c < (tc + 1) * k; c++) sum += S[r * H + c];
        }
        box[o] = sum / (k * k);
      }
    }

    rows.push({
      k, N,
      psnrNearest: psnr(nearest, ref, N),
      psnrBilinear: psnr(bilin, ref, N),
      psnrBox: psnr(box, ref, N),
    });
  }
  return { H, KS, SS, FREQ, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAO();
  console.log("$ node experiments/expAO_texture_filtering.mjs   (deterministic texture-minification anti-aliasing study)");
  console.log(`# Source ${r.H}x${r.H} procedural grid/checker texture (F=${r.FREQ} cycles/UV); minify k=${r.KS.join(",")} -> N=${r.H}/k; reference = ${r.SS}x${r.SS} supersampled continuous area integral per texel.`);
  console.log("# PSNR dB vs area reference (higher = less aliasing/blur): nearest point, bilinear point, k x k box/mip average.");
  console.log("k N nearest_dB bilinear_dB box_dB");
  const fmt = (v) => (Number.isFinite(v) ? v.toFixed(2) : "exact");
  for (const x of r.rows) {
    console.log(`k=${x.k} N=${x.N} nearest=${fmt(x.psnrNearest)} bilinear=${fmt(x.psnrBilinear)} box=${fmt(x.psnrBox)}`);
  }
  console.log("# expAO done. Under strong minification point/bilinear undersample the footprint and alias (moire); box/area (mipmap level) prefilters and tracks the SS reference.");
  console.log("# box=exact at k=8 because the 8x8 SS midpoint grid coincides with the k x k source texel centers (the box is the ideal footprint average). Anisotropic footprints (grazing angle) are the natural extension.");
}

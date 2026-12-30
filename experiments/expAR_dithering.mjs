// Experiment AR -- dithering / halftoning for low-bit-depth display output.
//
// After tone mapping (expAN) an LDR gradient can show banding; renderers and
// image pipelines add dither before quantization. This is a self-contained,
// deterministic, non-wavelet display-quantization study on a smooth
// gradient-like image: quantize to 1 bit (0/1) with four classic rules and
// compare both raw per-pixel PSNR and block-average (viewing low-pass) PSNR
// against the original grayscale. The block metric is the meaningful one for
// halftones: the spatial dot pattern encodes tone only after integration.
//
//   naive        : fixed 0.5 threshold (hard black/white bands)
//   white        : independent random threshold (white-noise dither)
//   bayer4       : ordered 4x4 Bayer threshold matrix
//   floydSteinberg: error diffusion (blue-noise-like distributed error)
//
// Read-only, no file writes. Reproduce:
//   node experiments/expAR_dithering.mjs
// Captured output: results/dithering.txt

import { mulberry32 } from "../src/rng.mjs";

const N = 256;
const BLOCK = 4; // viewing/integration block (N/BLOCK)^2 blocks

function buildImage() {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const u = (c + 0.5) / N;
      const v = (r + 0.5) / N;
      let x =
        0.5 +
        0.4 * (u - 0.5) +
        0.12 * Math.sin(2 * Math.PI * 2 * u + 0.7) * Math.cos(2 * Math.PI * 1.5 * v) +
        0.06 * Math.exp(-((u - 0.72) ** 2 + (v - 0.35) ** 2) / (2 * 0.08 ** 2));
      if (x < 0) x = 0;
      if (x > 1) x = 1;
      img[r * N + c] = x;
    }
  }
  return img;
}

const BAYER4 = [
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
];

function quantizeNaive(img) {
  const out = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) out[i] = img[i] >= 0.5 ? 1 : 0;
  return out;
}

function quantizeWhite(img, seed) {
  const rnd = mulberry32(seed);
  const out = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) out[i] = img[i] > rnd() ? 1 : 0;
  return out;
}

function quantizeBayer(img) {
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++) {
      const t = (BAYER4[r & 3][c & 3] + 0.5) / 16;
      out[r * N + c] = img[r * N + c] > t ? 1 : 0;
    }
  return out;
}

function quantizeFloydSteinberg(img) {
  const buf = img.slice();
  const out = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const i = r * N + c;
      const old = buf[i];
      const q = old >= 0.5 ? 1 : 0;
      out[i] = q;
      const err = old - q;
      if (c + 1 < N) buf[i + 1] += (err * 7) / 16;
      if (r + 1 < N) {
        if (c - 1 >= 0) buf[i + N - 1] += (err * 3) / 16;
        buf[i + N] += (err * 5) / 16;
        if (c + 1 < N) buf[i + N + 1] += err / 16;
      }
    }
  }
  return out;
}

function psnrRaw(a, ref) {
  let mse = 0;
  for (let i = 0; i < N * N; i++) { const d = a[i] - ref[i]; mse += d * d; }
  mse /= N * N;
  return mse > 0 ? 10 * Math.log10(1 / mse) : Infinity;
}

// Average BLOCK x BLOCK cells (viewing low-pass) for both images, then PSNR.
function blockPsnr(a, ref) {
  const nb = N / BLOCK;
  let mse = 0;
  for (let br = 0; br < nb; br++) {
    for (let bc = 0; bc < nb; bc++) {
      let sa = 0, sr = 0;
      for (let r = br * BLOCK; r < (br + 1) * BLOCK; r++)
        for (let c = bc * BLOCK; c < (bc + 1) * BLOCK; c++) {
          sa += a[r * N + c];
          sr += ref[r * N + c];
        }
      const da = sa / (BLOCK * BLOCK);
      const dr = sr / (BLOCK * BLOCK);
      const d = da - dr;
      mse += d * d;
    }
  }
  mse /= nb * nb;
  return mse > 0 ? 10 * Math.log10(1 / mse) : Infinity;
}

export function runExpAR({ seed = 20261230 } = {}) {
  const img = buildImage();
  const methods = [
    ["naive_threshold", quantizeNaive(img)],
    ["white_noise", quantizeWhite(img, seed)],
    ["bayer4_ordered", quantizeBayer(img)],
    ["floyd_steinberg", quantizeFloydSteinberg(img)],
  ];
  const rows = methods.map(([name, out]) => ({
    method: name,
    rawPsnr: psnrRaw(out, img),
    blockPsnr: blockPsnr(out, img),
  }));
  return { N, BLOCK, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAR();
  const f = (v) => (Number.isFinite(v) ? v.toFixed(2) : "exact");
  console.log("$ node experiments/expAR_dithering.mjs   (deterministic 1-bit dithering / halftone study)");
  console.log(`# Smooth gradient-like ${r.N}x${r.N} image quantized to 1 bit; block=${r.BLOCK}x${r.BLOCK} viewing average for the low-pass metric.`);
  console.log("# rawPSNR = per-pixel vs grayscale (not perceptual); blockPSNR = after area integration (halftone tone encoding).");
  console.log("method raw_dB block_dB");
  for (const x of r.rows) console.log(`${x.method} raw=${f(x.rawPsnr)} block=${f(x.blockPsnr)}`);
  console.log("# expAR done. Error diffusion / ordered dither distribute quantization error into high-frequency/blue-noise patterns that area integration removes, tracking gray levels; hard threshold bands.");
  console.log("# Caveat: the 4x4 integration block equals the Bayer4 period, so its block mean encodes tone exactly (highest block PSNR); Floyd-Steinberg spreads error across block boundaries and scores lower on this exact metric while typically showing less periodic texture. Raw PSNR is misleading here (naive is highest raw but worst after integration).");
}

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

export function runExpAE({ N = 256, levels = 6, sigma = 0.05, seed = 1 } = {}) {
  // deterministic PRNG
  let s = seed >>> 0;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return (s / 4294967296) * 2 - 1; };
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    const noisy = new Float64Array(N * N);
    for (let i = 0; i < img.length; i++) noisy[i] = img[i] + sigma * rnd();
    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(noisy, N, levels, bank.h);
      // VisuShrink universal threshold
      const thr = sigma * Math.sqrt(2 * Math.log(N * N));
      const den = new Float64Array(coefs.length);
      for (let i = 0; i < coefs.length; i++) {
        const v = coefs[i];
        den[i] = Math.abs(v) > thr ? Math.sign(v) * (Math.abs(v) - thr) : 0;
      }
      // keep DC (approx) intact
      const dc = N >> levels;
      const c0 = dwt2(img, N, levels, bank.h);
      for (let r = 0; r < dc; r++) for (let c = 0; c < dc; c++) den[r * N + c] = c0[r * N + c];
      const recon = idwt2(den, N, levels, bank.h);
      let errN = 0, errD = 0, en = 0;
      for (let i = 0; i < img.length; i++) { errN += (noisy[i] - img[i]) ** 2; errD += (recon[i] - img[i]) ** 2; en += img[i] ** 2; }
      rows.push({ field: fname, bank: bname, noisyPsnr: 10 * Math.log10(en / errN), denoisedPsnr: 10 * Math.log10(en / errD) });
    }
  }
  return { N, levels, sigma, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAE();
  for (const x of r.rows) console.log(x.field, x.bank, "noisy", x.noisyPsnr.toFixed(2), "denoised", x.denoisedPsnr.toFixed(2));
}

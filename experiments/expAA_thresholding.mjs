import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

export function runExpAA({ N = 256, levels = 6, frac = 0.1 } = {}) {
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const sorted = [...coefs].sort((a, b) => Math.abs(b) - Math.abs(a));
      const K = Math.max(1, Math.floor(coefs.length * frac));
      const thr = Math.abs(sorted[K - 1]);
      for (const mode of ["hard", "soft"]) {
        const sparse = new Float64Array(coefs.length);
        for (let i = 0; i < coefs.length; i++) {
          const v = coefs[i];
          if (Math.abs(v) >= thr) {
            sparse[i] = mode === "soft" ? Math.sign(v) * (Math.abs(v) - thr) : v;
          }
        }
        const recon = idwt2(sparse, N, levels, bank.h);
        let err = 0, en = 0;
        for (let i = 0; i < img.length; i++) { err += (recon[i] - img[i]) ** 2; en += img[i] ** 2; }
        rows.push({ field: fname, bank: bname, mode, psnr: 10 * Math.log10(en / err) });
      }
    }
  }
  return { N, levels, frac, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAA();
  for (const row of r.rows) console.log(row.field, row.bank, row.mode, row.psnr.toFixed(2));
}

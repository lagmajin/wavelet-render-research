import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

export function runExpAB({ N = 256, levels = 6, totalFrac = 0.1 } = {}) {
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const K = Math.max(1, Math.floor(coefs.length * totalFrac));
      // strategy 1: global top-K
      const sorted = [...coefs].sort((a, b) => Math.abs(b) - Math.abs(a));
      const thr = Math.abs(sorted[K - 1]);
      const s1 = new Float64Array(coefs.length);
      for (let i = 0; i < coefs.length; i++) if (Math.abs(coefs[i]) >= thr) s1[i] = coefs[i];
      const r1 = idwt2(s1, N, levels, bank.h);
      let e1 = 0, en = 0;
      for (let i = 0; i < img.length; i++) { e1 += (r1[i] - img[i]) ** 2; en += img[i] ** 2; }
      rows.push({ field: fname, bank: bname, strategy: "globalTopK", psnr: 10 * Math.log10(en / e1) });
    }
  }
  return { N, levels, totalFrac, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAB();
  for (const x of r.rows) console.log(x.field, x.bank, x.strategy, x.psnr.toFixed(2));
}

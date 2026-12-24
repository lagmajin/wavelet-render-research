import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

export function runExpAC({ N = 256, levels = 6, frac = 0.1 } = {}) {
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const totalK = Math.max(1, Math.floor(coefs.length * frac));
      // Strategy A: global top-K (baseline)
      const sorted = [...coefs].sort((a, b) => Math.abs(b) - Math.abs(a));
      const thr = Math.abs(sorted[totalK - 1]);
      const sA = new Float64Array(coefs.length);
      for (let i = 0; i < coefs.length; i++) if (Math.abs(coefs[i]) >= thr) sA[i] = coefs[i];
      // Strategy B: per-level equal budget (each of `levels` detail levels gets totalK/levels)
      const perLevel = Math.max(1, Math.floor(totalK / levels));
      const sB = new Float64Array(coefs.length);
      for (let lev = 0; lev < levels; lev++) {
        const M = N >> lev;
        const half = M >> 1;
        // collect detail indices for this level
        const idx = [];
        for (let r = half; r < M; r++) for (let c = 0; c < half; c++) idx.push(r * N + c);
        for (let r = 0; r < half; r++) for (let c = half; c < M; c++) idx.push(r * N + c);
        for (let r = half; r < M; r++) for (let c = half; c < M; c++) idx.push(r * N + c);
        const vals = idx.map(i => ({ i, a: Math.abs(coefs[i]) })).sort((x, y) => y.a - x.a);
        for (let k = 0; k < Math.min(perLevel, vals.length); k++) sB[vals[k].i] = coefs[vals[k].i];
      }
      // DC (approx) coefficients always kept
      const dcSize = N >> levels;
      for (let r = 0; r < dcSize; r++) for (let c = 0; c < dcSize; c++) { sA[r * N + c] = coefs[r * N + c]; sB[r * N + c] = coefs[r * N + c]; }
      for (const [name, s] of [["globalTopK", sA], ["perLevelEqual", sB]]) {
        const recon = idwt2(s, N, levels, bank.h);
        let err = 0, en = 0;
        for (let i = 0; i < img.length; i++) { err += (recon[i] - img[i]) ** 2; en += img[i] ** 2; }
        rows.push({ field: fname, bank: bname, strategy: name, psnr: 10 * Math.log10(en / err) });
      }
    }
  }
  return { N, levels, frac, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAC();
  for (const x of r.rows) console.log(x.field, x.bank, x.strategy, x.psnr.toFixed(2));
}

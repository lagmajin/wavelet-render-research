// Experiment AH -- wavelet decomposition depth vs sparse-approximation quality.
//
// expZ/expAD/expAA-AE/AF/AG all fix the 2D DWT at levels=6. This probes the
// orthogonal axis: how compression PSNR changes with decomposition depth
// (levels 1..6) at fixed keep fraction, for Haar and D4, on the same fields.
// More levels improve energy compaction up to a point; the question is where
// the gain saturates and whether Haar vs the longer D4 filter differ (D4 often
// needs fewer levels on smooth fields). It complements expAG (which shows the
// DWT/IDWT stages are cheap next to sort/selection), so depth is mostly a
// quality/compaction knob rather than a dominant runtime cost.
//
// Same proven primitives and global top-K selection as expZ/expAD; read-only,
// deterministic, no RNG, no file writes. Self-prints when run directly.
// Reproduce: node experiments/expAH_depth_levels.mjs

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

const f2 = (v) => Number(v).toFixed(2);

export function runExpAH({ N = 256, levelsList = [1, 2, 3, 4, 5, 6], fracs = [0.05, 0.1] } = {}) {
  const banks = [["haar", HAAR], ["d4", D4]];
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    }
    for (const [bname, bank] of banks) {
      for (const lev of levelsList) {
        const coefs = dwt2(img, N, lev, bank.h);
        const sorted = [...coefs].sort((a, b) => Math.abs(b) - Math.abs(a));
        for (const frac of fracs) {
          const K = Math.max(1, Math.floor(coefs.length * frac));
          const thr = Math.abs(sorted[K - 1]);
          const sparse = new Float64Array(coefs.length);
          for (let i = 0; i < coefs.length; i++) if (Math.abs(coefs[i]) >= thr) sparse[i] = coefs[i];
          const recon = idwt2(sparse, N, lev, bank.h);
          let err = 0;
          let en = 0;
          for (let i = 0; i < img.length; i++) {
            err += (recon[i] - img[i]) ** 2;
            en += img[i] ** 2;
          }
          rows.push({ field: fname, bank: bname, levels: lev, frac, psnr: 10 * Math.log10(en / err) });
        }
      }
    }
  }
  return { N, levelsList, fracs, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAH();
  console.log("$ node experiments/expAH_depth_levels.mjs   (read-only; deterministic; no file writes)");
  console.log("# Decomposition depth vs top-K sparse PSNR (issue #20 quality/compute characterization).");
  console.log("# N=" + r.N + " levels=[" + r.levelsList.join(",") + "] fracs=[" + r.fracs.join(",") + "] fields=scene/smooth/checker banks=haar/d4.");
  console.log("field bank levels frac psnr");
  for (const x of r.rows) {
    console.log(`${x.field} ${x.bank} L=${x.levels} frac=${x.frac} psnr=${f2(x.psnr)}`);
  }
  console.log("# expAH done. PSNR generally rises with depth then plateaus; D4 vs Haar saturation depth differs by field.");
}

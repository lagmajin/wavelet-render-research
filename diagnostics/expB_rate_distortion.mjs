// Verification: does a rate-distortion split criterion close the smooth-field
// bias gap without losing the scene advantage?
//
// "variance": split the leaf with the largest area * within-block variance.
// "rate-distortion": split only while the bias reduction per sample of a split,
// A_b D_b^2 / (4 K), exceeds the best variance reduction per sample from just
// drawing one more sample, max_b A_b D_b^2 / n_b^2. Split cost K is swept too,
// since 4K is what keeps the partition coarse.

import { FIELDS } from "../src/fields.mjs";
import {
  adaptiveRender,
  uniformRender,
  groundTruth,
  mseGT,
  GRID,
} from "../experiments/expB_adaptive_sampling.mjs";
import { mean } from "../src/metrics.mjs";

const PIXEL_LEVEL = Math.log2(GRID);

const CONFIGS = [
  { name: "variance, K=8", opts: { criterion: "variance", splitSamples: 8 } },
  { name: "rate-distortion, K=8", opts: { criterion: "rate-distortion", splitSamples: 8 } },
  { name: "rate-distortion, K=4", opts: { criterion: "rate-distortion", splitSamples: 4 } },
  { name: "rate-distortion, K=2", opts: { criterion: "rate-distortion", splitSamples: 2 } },
  { name: "variance, K=2", opts: { criterion: "variance", splitSamples: 2 } },
];

function bestUniform(field, gt, budget, seeds) {
  let best = Infinity;
  let bestLevel = -1;
  for (let level = 2; level <= PIXEL_LEVEL; level++) {
    if (4 ** level > budget) continue;
    const errs = [];
    for (let s = 0; s < seeds; s++) errs.push(Math.sqrt(mseGT(uniformRender(field, budget, 7 + s, level), gt)));
    const m = mean(errs);
    if (m < best) {
      best = m;
      bestLevel = level;
    }
  }
  return { rmse: best, level: bestLevel };
}

export function runBRateDistortion({ budgets = [1024, 4096, 16384], seeds = 3 } = {}) {
  const rows = [];
  for (const fname of ["scene", "smooth"]) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    for (const budget of budgets) {
      const ub = bestUniform(field, gt, budget, seeds);
      for (const cfg of CONFIGS) {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const res = adaptiveRender(field, budget, 100 + s, cfg.opts);
          errs.push(Math.sqrt(mseGT(res.img, gt)));
        }
        const rmse = mean(errs);
        rows.push({ field: fname, budget, config: cfg.name, rmse, ubest: ub.rmse, bestLevel: ub.level, ratio: rmse / ub.rmse });
      }
    }
  }
  return rows;
}

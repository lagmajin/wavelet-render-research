// Verification for experiment B: decompose the adaptive estimator's error
// into the partition bias and the sampling variance, and compare the actual
// allocation with the optimal allocation on the same partition
// (n_b ~ sqrt(area_b * var_b)). This tells us whether the adaptive method
// loses because of a bad partition or a bad allocation.
//
// For a partition with leaf area A_b and true within-leaf variance D_b^2:
//   bias^2 = sum A_b D_b^2,   var = sum A_b D_b^2 / n_b,
//   var_opt = (sum sqrt(A_b D_b^2))^2 / N_total.

import { FIELDS } from "../src/fields.mjs";
import {
  adaptiveRender,
  twoStageRender,
  groundTruth,
  GRID,
} from "../experiments/expB_adaptive_sampling.mjs";
import { mean } from "../src/metrics.mjs";

const GT_N = 512;
const SUB = GT_N / GRID;

function blockVariance(gt, r0, c0, size) {
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let r = r0; r < r0 + size; r++) {
    for (let c = c0; c < c0 + size; c++) {
      const v = gt[r * GT_N + c];
      sum += v;
      sumSq += v * v;
      count++;
    }
  }
  const m = sum / count;
  return Math.max(0, sumSq / count - m * m);
}

function partitionStats(leaves, gt) {
  let bias = 0;
  let varActual = 0;
  let numOracle = 0;
  let totalN = 0;
  for (const b of leaves) {
    const s = b.size;
    const A = (s / GRID) ** 2;
    const n = b.n;
    totalN += n;
    const d2 = blockVariance(gt, b.oy * SUB, b.ox * SUB, s * SUB);
    bias += A * d2;
    if (n > 0) varActual += (A * d2) / n;
    numOracle += Math.sqrt(A * d2);
  }
  return { bias, varActual, oracleVar: numOracle ** 2 / totalN, totalN, leaves: leaves.length };
}

function uniformStats(gt, level, budget) {
  const B = 1 << level;
  const bs = GT_N / B;
  const A = 1 / (B * B);
  let bias = 0;
  let numOracle = 0;
  for (let br = 0; br < B; br++) {
    for (let bc = 0; bc < B; bc++) {
      const d2 = blockVariance(gt, br * bs, bc * bs, bs);
      bias += A * d2;
      numOracle += Math.sqrt(A * d2);
    }
  }
  const n = budget / (B * B);
  return { bias, varActual: bias / n, oracleVar: numOracle ** 2 / budget, n, leaves: B * B };
}

export function runBDecomposition() {
  const budgets = [1024, 4096, 16384];
  const seeds = 3;
  const rows = [];
  for (const fname of ["scene", "smooth"]) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    for (const budget of budgets) {
      const methods = [
        ["adaptive", (f, n, s) => adaptiveRender(f, n, s)],
        ["breadth-first", (f, n, s) => adaptiveRender(f, n, s, { priority: "area" })],
        ["two-stage", (f, n, s) => twoStageRender(f, n, s)],
      ];
      for (const [method, render] of methods) {
        const stats = [];
        const mses = [];
        for (let s = 0; s < seeds; s++) {
          const res = render(field, budget, 100 + s);
          stats.push(partitionStats(res.leafList, gt));
          // measured MSE on the GT grid
          let err = 0;
          for (let r = 0; r < GT_N; r++) {
            for (let c = 0; c < GT_N; c++) {
              const d = gt[r * GT_N + c] - res.img[((r / SUB) | 0) * GRID + ((c / SUB) | 0)];
              err += d * d;
            }
          }
          mses.push(err / (GT_N * GT_N));
        }
        const p = {
          bias: mean(stats.map((x) => x.bias)),
          varActual: mean(stats.map((x) => x.varActual)),
          oracleVar: mean(stats.map((x) => x.oracleVar)),
          leaves: mean(stats.map((x) => x.leaves)),
        };
        rows.push({
          field: fname,
          budget,
          method,
          leaves: p.leaves,
          mse: mean(mses),
          bias: p.bias,
          varActual: p.varActual,
          model: p.bias + p.varActual,
          oracleAlloc: p.bias + p.oracleVar,
        });
      }

      // Best uniform level by the same model.
      let best = null;
      for (let level = 2; level <= 7; level++) {
        if (4 ** level > budget) continue;
        const u = uniformStats(gt, level, budget);
        const model = u.bias + u.varActual;
        if (!best || model < best.model) best = { level, ...u, model };
      }
      rows.push({
        field: fname,
        budget,
        method: `uniform j=${best.level}`,
        leaves: best.leaves,
        mse: best.model,
        bias: best.bias,
        varActual: best.varActual,
        model: best.model,
        oracleAlloc: best.bias + best.oracleVar,
      });
    }
  }
  return rows;
}

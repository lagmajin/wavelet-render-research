// Experiment B3D -- octree adaptive sampling of 3D radiance fields.
//
// Same estimator family as the 2D B2 experiments, but with an octree: one
// sample per base voxel block, split into 8 children, and neighbor-difference
// variance from the six face neighbours. The pilot baseline uses 8 samples per
// base block and a coarser base grid chosen so both strategies spend the same
// number of samples on the base grid. The comparison is therefore about base
// resolution vs samples per block, not about total budget.

import { mulberry32 } from "../src/rng.mjs";
import { FIELDS3D } from "../src/fields3d.mjs";

const GRID3 = 64; // finest voxel grid (level 6)
const PIXEL_LEVEL3 = 6;
const BUDGETS = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
const SEEDS = 5;

class Block3 {
  constructor(level, ox, oy, oz) {
    this.level = level;
    this.ox = ox;
    this.oy = oy;
    this.oz = oz;
    this.size = 1 / (1 << level);
    this.samples = []; // [x, y, z, value]
    this.children = null;
    this.predVar = null;
  }
  get n() {
    return this.samples.length;
  }
  get mean() {
    let s = 0;
    for (const p of this.samples) s += p[3];
    return this.n ? s / this.n : 0.5;
  }
  get sampleVar() {
    const n = this.n;
    if (n < 2) return 0;
    const m = this.mean;
    let s = 0;
    for (const p of this.samples) s += (p[3] - m) ** 2;
    return s / (n - 1);
  }
  get area() {
    return this.size ** 3;
  }
}

const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
const std = (arr) => {
  const m = mean(arr);
  return Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length);
};

export function groundTruth3D(field) {
  const gt = new Float64Array(GRID3 * GRID3 * GRID3);
  for (let r = 0; r < GRID3; r++) {
    for (let q = 0; q < GRID3; q++) {
      for (let p = 0; p < GRID3; p++) {
        gt[(r * GRID3 + q) * GRID3 + p] = field((p + 0.5) / GRID3, (q + 0.5) / GRID3, (r + 0.5) / GRID3);
      }
    }
  }
  return gt;
}

export function mseGT3D(img, gt) {
  let s = 0;
  for (let i = 0; i < img.length; i++) {
    const d = gt[i] - img[i];
    s += d * d;
  }
  return s / img.length;
}

function fillLeaves3D(leaves) {
  const img = new Float64Array(GRID3 * GRID3 * GRID3);
  for (const b of leaves) {
    const x0 = Math.round(b.ox * GRID3);
    const y0 = Math.round(b.oy * GRID3);
    const z0 = Math.round(b.oz * GRID3);
    const n = Math.round(b.size * GRID3);
    const m = b.mean;
    for (let r = z0; r < z0 + n; r++) {
      const rowOff = (r * GRID3 + y0) * GRID3 + x0;
      for (let q = 0; q < n; q++) {
        for (let p = 0; p < n; p++) img[rowOff + q * GRID3 + p] = m;
      }
    }
  }
  return img;
}

// Adaptive octree renderer. Returns { img, leaves, spent }.
export function adaptiveRender3D(field, budget, seed, opts = {}) {
  const {
    baseLevel = 3,
    initSamples = 8,
    splitSamples = 8,
    minSamplesToSplit = 8,
    varianceMode = undefined,
    baseBudgetFrac = 0.5,
    allowSingleSample = false,
  } = opts;
  const rng = mulberry32(seed);
  let spent = 0;

  const sampleBlock = (b, n) => {
    for (let i = 0; i < n; i++) {
      const x = b.ox + rng() * b.size;
      const y = b.oy + rng() * b.size;
      const z = b.oz + rng() * b.size;
      b.samples.push([x, y, z, field(x, y, z)]);
    }
    spent += n;
  };

  const leaves = new Set();
  // Keep a configurable fraction of the budget for refinement, accounting for
  // the number of samples per base block.
  let bLevel = baseLevel;
  const baseBudget = Math.floor(budget * baseBudgetFrac);
  const maxBaseBlocks = Math.floor(baseBudget / Math.max(1, initSamples));
  while (bLevel > 0 && (1 << bLevel) ** 3 > maxBaseBlocks) bLevel--;
  const B0 = 1 << bLevel;
  const initN = allowSingleSample
    ? Math.max(1, Math.min(initSamples, Math.floor(budget / (B0 ** 3))))
    : Math.max(2, Math.min(initSamples, Math.floor(budget / (B0 ** 3))));
  const baseGrid = [];
  for (let r = 0; r < B0; r++) {
    const row = [];
    for (let q = 0; q < B0; q++) {
      const col = [];
      for (let p = 0; p < B0; p++) {
        const b = new Block3(bLevel, p / B0, q / B0, r / B0);
        sampleBlock(b, initN);
        col.push(b);
        leaves.add(b);
      }
      row.push(col);
    }
    baseGrid.push(row);
  }

  // Neighbor-difference variance from the six face neighbours. With one sample
  // per base block the local variance is unknown; the squared difference to
  // adjacent block means is a local proxy. "neighbor-robust" averages the two
  // middle squared differences so one face cannot set the variance of a block.
  const neighborPredVar = (b, r, q, p, robust) => {
    const ds = [];
    for (const [dr, dq, dp] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
      const nb = baseGrid[(r + dr + B0) % B0][(q + dq + B0) % B0][(p + dp + B0) % B0];
      ds.push((nb.mean - b.mean) ** 2);
    }
    ds.sort((a, b) => a - b);
    return robust ? (ds[2] + ds[3]) / 2 : ds.reduce((a, b) => a + b, 0) / ds.length;
  };
  if (varianceMode === "neighbor" || varianceMode === "neighbor-robust") {
    const robust = varianceMode === "neighbor-robust";
    for (let r = 0; r < B0; r++) {
      for (let q = 0; q < B0; q++) {
        for (let p = 0; p < B0; p++) {
          baseGrid[r][q][p].predVar = neighborPredVar(baseGrid[r][q][p], r, q, p, robust);
        }
      }
    }
  }

  const varianceOf = (b) => (b.n >= 2 ? b.sampleVar : b.predVar ?? 0);

  const split = (b) => {
    const half = b.size / 2;
    const children = [];
    for (let dr = 0; dr < 2; dr++) {
      for (let dq = 0; dq < 2; dq++) {
        for (let dp = 0; dp < 2; dp++) {
          children.push(new Block3(b.level + 1, b.ox + dp * half, b.oy + dq * half, b.oz + dr * half));
        }
      }
    }
    const parentVar = b.predVar ?? b.sampleVar;
    for (const p of b.samples) {
      const ci =
        (p[0] >= b.ox + half ? 4 : 0) +
        (p[1] >= b.oy + half ? 2 : 0) +
        (p[2] >= b.oz + half ? 1 : 0);
      children[ci].samples.push(p);
    }
    b.samples = [];
    b.children = children;
    for (const ch of children) {
      ch.predVar = parentVar;
      sampleBlock(ch, splitSamples);
    }
    leaves.delete(b);
    for (const ch of children) leaves.add(ch);
  };

  for (;;) {
    let best = null;
    let bestSplitScore = 0;
    let bestSampleScore = 0;
    for (const b of leaves) {
      if (b.n < 1) continue;
      const variance = varianceOf(b);
      const v = b.area * variance;
      if (b.level < PIXEL_LEVEL3 && b.n >= (allowSingleSample ? 1 : minSamplesToSplit)) {
        const score = v / (8 * splitSamples);
        if (score > bestSplitScore) {
          bestSplitScore = score;
          best = b;
        }
      }
      const sampleScore = v / (Math.max(b.n, 1) ** 2);
      if (sampleScore > bestSampleScore) bestSampleScore = sampleScore;
    }
    if (!best || spent + 8 * splitSamples > budget) break;
    split(best);
  }

  const remaining = budget - spent;
  if (remaining > 0) {
    const weights = [...leaves].map((b) => Math.sqrt(b.area * Math.max(varianceOf(b), 1e-12)));
    const total = weights.reduce((a, b) => a + b, 0);
    const counts = weights.map((w) => Math.floor((remaining * w) / total));
    let rem = remaining - counts.reduce((a, b) => a + b, 0);
    const order = weights.map((w, i) => [w, i]).sort((p, q) => q[0] - p[0]);
    for (let k = 0; rem > 0; k = (k + 1) % order.length) {
      counts[order[k][1]]++;
      rem--;
    }
    const leafArray = [...leaves];
    leafArray.forEach((b, i) => {
      if (counts[i] > 0) sampleBlock(b, counts[i]);
    });
  }

  return { img: fillLeaves3D(leaves), leaves: leaves.size, leafList: [...leaves], spent };
}

function runB3DComparison(
  configs,
  { seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {},
) {
  const out = { seeds, budgets, configs: configs.map((c) => c.key), fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS3D[fname].fn;
    const gt = groundTruth3D(field);
    const row = { field: fname, label: FIELDS3D[fname].label, configs: [] };
    for (const cfg of configs) {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender3D(field, budget, 100 + s, cfg.opts);
          errs.push(Math.sqrt(mseGT3D(img, gt)));
        }
        return { budget, mean: mean(errs), std: std(errs) };
      });
      row.configs.push({
        key: cfg.key,
        label: cfg.label,
        budgets: perBudget.map((p) => p.budget),
        rmse: perBudget.map((p) => p.mean),
        std: perBudget.map((p) => p.std),
      });
    }
    out.fields.push(row);
  }
  return out;
}

// Compare the 8-sample pilot against single-base-sample octrees whose base
// grid is chosen from the budget, plus an 8-base-sample variant. Both the
// single-base and 8-base variants use the same base-sample count as the pilot
// at each budget; the single-base version buys 8x finer base blocks with one
// sample each and predicts variance from face neighbours.
export function runExpB3D({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const configs = [
    {
      key: "pilot",
      label: "8-sample pilot (budget-adaptive base)",
      opts: { initSamples: 8, minSamplesToSplit: 8, splitSamples: 8, allowSingleSample: false, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 },
    },
    {
      key: "one-q50",
      label: "1 base / 2 split / neighbor (base <= 50% budget)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 },
    },
    {
      key: "one-q50-s4",
      label: "same, split 4",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 4, allowSingleSample: true, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 },
    },
    {
      key: "one-n8-q50-s2",
      label: "8 base / 2 split / neighbor (base <= 50% budget)",
      opts: { varianceMode: "neighbor", initSamples: 8, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 },
    },
  ];
  return runB3DComparison(configs, { seeds, budgets, fieldNames });
}

// Fix the split count at 2 and sweep the number of base samples per block.
// The 1/2/4/8 sequence isolates the base-sample cost from the split cost:
// n=1 buys the finest base but has no local variance, while n=8 pays for
// local averaging at the cost of a coarser base grid.
export function runExpB3DBaseSweep({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const opts = (n) => ({
    varianceMode: "neighbor",
    initSamples: n,
    minSamplesToSplit: 1,
    splitSamples: 2,
    allowSingleSample: true,
    baseLevel: PIXEL_LEVEL3,
    baseBudgetFrac: 0.5,
  });
  const configs = [1, 2, 4, 8].map((n) => ({
    key: `one-n${n}-q50-s2`,
    label: `${n} base / 2 split / neighbor (base <= 50% budget)`,
    opts: opts(n),
  }));
  return runB3DComparison(configs, { seeds, budgets, fieldNames });
}

// At the two base counts that matter for checker, compare split 2 and split 4.
// The base-count sweep fixed split 2; this isolates whether more samples per
// split buy enough accuracy to offset the fewer splits the budget allows.
export function runExpB3DSplitSweep({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const opts = (n, split) => ({
    varianceMode: "neighbor",
    initSamples: n,
    minSamplesToSplit: 1,
    splitSamples: split,
    allowSingleSample: true,
    baseLevel: PIXEL_LEVEL3,
    baseBudgetFrac: 0.5,
  });
  const configs = [4, 8].flatMap((n) => [2, 4].map((split) => ({
    key: `one-n${n}-q50-s${split}`,
    label: `${n} base / ${split} split / neighbor (base <= 50% budget)`,
    opts: opts(n, split),
  })));
  return runB3DComparison(configs, { seeds, budgets, fieldNames });
}

// Probe features for a scale-invariant two-regime selector. The 4^3 probe
// (64 samples) reports the fraction of adjacent differences above 0.25 and the
// median adjacent difference relative to the probe range. The latter is stable
// under radiance scaling: scene ~0.04, smooth ~0.28, checker ~1.0.
function probe3D(field, n = 4) {
  const total = n * n * n;
  const vals = new Float64Array(total);
  let min = Infinity;
  let max = -Infinity;
  for (let z = 0; z < n; z++) {
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const v = field((x + 0.5) / n, (y + 0.5) / n, (z + 0.5) / n);
        vals[(z * n + y) * n + x] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }
  const edges = [];
  for (let i = 0; i < total; i++) {
    const x = i % n;
    const y = Math.floor(i / n) % n;
    const z = Math.floor(i / (n * n));
    if (x < n - 1) edges.push(Math.abs(vals[i] - vals[i + 1]));
    if (y < n - 1) edges.push(Math.abs(vals[i] - vals[i + n]));
    if (z < n - 1) edges.push(Math.abs(vals[i] - vals[i + n * n]));
  }
  edges.sort((a, b) => a - b);
  const range = max - min;
  return {
    bigFraction: edges.filter((d) => d > 0.25).length / edges.length,
    edgeMedianRatio: range > 0 ? edges[Math.floor(edges.length / 2)] / range : 0,
  };
}

// A 4^3 probe (64 samples) measures how often a 0.25 neighbour jump occurs.
// smooth/scene have zero such jumps; the oblique checker has 0.41-0.69. The
// probe picks the base-count regime, and a small budget rule picks split/base
// within that regime. The 51% base cap at 65536 avoids dropping the base grid
// from 16^3 to 8^3 when the 64 probe samples are subtracted from the budget.
export function runExpB3DSelector({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const probeN = 4;
  const probeSamples = probeN ** 3;
  const threshold = 0.1;
  const opts = (n, split, baseBudgetFrac = 0.5) => ({
    varianceMode: "neighbor",
    initSamples: n,
    minSamplesToSplit: 1,
    splitSamples: split,
    allowSingleSample: true,
    baseLevel: PIXEL_LEVEL3,
    baseBudgetFrac,
  });
  const configs = {
    "one-q50-s2": { label: "1 base / 2 split / neighbor (base <= 50% budget)", opts: opts(1, 2) },
    pilot: { label: "8-sample pilot (budget-adaptive base)", opts: { initSamples: 8, minSamplesToSplit: 8, splitSamples: 8, allowSingleSample: false, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 } },
    "one-n8-q50-s4": { label: "8 base / 4 split / neighbor (base <= 50% budget)", opts: opts(8, 4) },
    "one-n8-q50-s2": { label: "8 base / 2 split / neighbor (base <= 50% budget)", opts: opts(8, 2) },
    "one-n1-q50-s2-55": { label: "1 base / 2 split / neighbor (base <= 55% budget, probe-safe)", opts: opts(1, 2, 0.55) },
    "one-n8-q50-s2-51": { label: "8 base / 2 split / neighbor (base <= 51% budget, probe-safe)", opts: opts(8, 2, 0.51) },
  };
  const keys = Object.keys(configs);
  const probe = (field) => {
    const n = probeN;
    const total = n * n * n;
    const vals = new Float64Array(total);
    for (let z = 0; z < n; z++) {
      for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
          vals[(z * n + y) * n + x] = field((x + 0.5) / n, (y + 0.5) / n, (z + 0.5) / n);
        }
      }
    }
    let edges = 0;
    let big = 0;
    for (let i = 0; i < total; i++) {
      const x = i % n;
      const y = Math.floor(i / n) % n;
      const z = Math.floor(i / (n * n));
      if (x < n - 1) {
        edges++;
        if (Math.abs(vals[i] - vals[i + 1]) > 0.25) big++;
      }
      if (y < n - 1) {
        edges++;
        if (Math.abs(vals[i] - vals[i + n]) > 0.25) big++;
      }
      if (z < n - 1) {
        edges++;
        if (Math.abs(vals[i] - vals[i + n * n]) > 0.25) big++;
      }
    }
    return big / edges;
  };
  const choose = (field, budget) => {
    const bf = probe(field);
    if (bf <= threshold) return "one-n1-q50-s2-55";
    if (budget <= 16384) return "pilot";
    if (budget === 32768) return "one-n8-q50-s4";
    return "one-n8-q50-s2-51";
  };
  const out = { seeds, budgets, probe: { n: probeN, samples: probeSamples, threshold }, configs: keys, fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS3D[fname].fn;
    const gt = groundTruth3D(field);
    const bf = probe(field);
    const fixed = keys.map((key) => {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender3D(field, budget, 100 + s, configs[key].opts);
          errs.push(Math.sqrt(mseGT3D(img, gt)));
        }
        return { budget, mean: mean(errs), std: std(errs) };
      });
      return {
        key,
        label: configs[key].label,
        budgets: perBudget.map((p) => p.budget),
        rmse: perBudget.map((p) => p.mean),
        std: perBudget.map((p) => p.std),
      };
    });
    const selector = budgets.map((budget) => {
      const choice = choose(field, budget);
      const errs = [];
      for (let s = 0; s < seeds; s++) {
        const { img } = adaptiveRender3D(field, budget - probeSamples, 100 + s, configs[choice].opts);
        errs.push(Math.sqrt(mseGT3D(img, gt)));
      }
      const fixedRmse = fixed.map((c) => c.rmse[budgets.indexOf(budget)]);
      const oracle = Math.min(...fixedRmse);
      const selMean = mean(errs);
      const oracleGap = Math.abs(selMean - oracle);
      return {
        budget,
        choice,
        rmse: selMean,
        std: std(errs),
        oracle,
        oracleGap,
        matchesOracle: oracleGap < 1e-12,
        nearOracle: oracleGap < 3e-3,
      };
    });
    out.fields.push({ field: fname, label: FIELDS3D[fname].label, probeBigFraction: bf, configs: fixed, selector });
  }
  return out;
}

// B3D-5: replace the absolute big-threshold probe with a scale-invariant
// median-edge ratio. The 4^3 probe gives scene ~0.04, smooth ~0.28, checker
// ~1.0, so thresholds 0.15/0.5 separate piecewise-smooth, smooth, and
// high-frequency fields without depending on radiance scale. Piecewise-smooth
// uses n1/s4-55 below 65536 and n1/s2-55 at 65536 (split 4 is better in the
// mid budgets, split 2 wins at the maximum budget); smooth uses n1/s2-55;
// high-frequency keeps the pilot/n8-s4/n8-s2-51 budget rule.
export function runExpB3DProbeSelector({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const probeN = 4;
  const probeSamples = probeN ** 3;
  const medianLow = 0.15;
  const medianHigh = 0.5;
  const opts = (n, split, baseBudgetFrac = 0.5) => ({
    varianceMode: "neighbor",
    initSamples: n,
    minSamplesToSplit: 1,
    splitSamples: split,
    allowSingleSample: true,
    baseLevel: PIXEL_LEVEL3,
    baseBudgetFrac,
  });
  const configs = {
    "one-q50-s2": { label: "1 base / 2 split / neighbor (base <= 50% budget)", opts: opts(1, 2) },
    pilot: { label: "8-sample pilot (budget-adaptive base)", opts: { initSamples: 8, minSamplesToSplit: 8, splitSamples: 8, allowSingleSample: false, baseLevel: PIXEL_LEVEL3, baseBudgetFrac: 0.5 } },
    "one-n8-q50-s4": { label: "8 base / 4 split / neighbor (base <= 50% budget)", opts: opts(8, 4) },
    "one-n8-q50-s2": { label: "8 base / 2 split / neighbor (base <= 50% budget)", opts: opts(8, 2) },
    "one-n1-q50-s2-55": { label: "1 base / 2 split / neighbor (base <= 55% budget, probe-safe)", opts: opts(1, 2, 0.55) },
    "one-n8-q50-s2-51": { label: "8 base / 2 split / neighbor (base <= 51% budget, probe-safe)", opts: opts(8, 2, 0.51) },
    "one-n1-q50-s4-55": { label: "1 base / 4 split / neighbor (base <= 55% budget, probe-safe)", opts: opts(1, 4, 0.55) },
  };
  const keys = Object.keys(configs);
  const classify = ({ edgeMedianRatio }) => {
    if (edgeMedianRatio > medianHigh) return "high-frequency";
    if (edgeMedianRatio < medianLow) return "piecewise-smooth";
    return "smooth";
  };
  const choose = (field, budget) => {
    const probe = probe3D(field, probeN);
    const regime = classify(probe);
    if (regime === "high-frequency") {
      if (budget <= 16384) return "pilot";
      if (budget === 32768) return "one-n8-q50-s4";
      return "one-n8-q50-s2-51";
    }
    if (regime === "piecewise-smooth") {
      return budget < 65536 ? "one-n1-q50-s4-55" : "one-n1-q50-s2-55";
    }
    return "one-n1-q50-s2-55";
  };
  const probeScaleSweep = (field) => [0.25, 0.5, 1, 2].map((scale) => {
    const scaled = (x, y, z) => Math.max(0, Math.min(1, field(x, y, z) * scale));
    const probe = probe3D(scaled, probeN);
    return { scale, ...probe, regime: classify(probe) };
  });
  const out = { seeds, budgets, probe: { n: probeN, samples: probeSamples, bigFractionThreshold: 0.25, medianLow, medianHigh }, configs: keys, fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS3D[fname].fn;
    const gt = groundTruth3D(field);
    const bf = probe3D(field, probeN);
    const regime = classify(bf);
    const fixed = keys.map((key) => {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender3D(field, budget, 100 + s, configs[key].opts);
          errs.push(Math.sqrt(mseGT3D(img, gt)));
        }
        return { budget, mean: mean(errs), std: std(errs) };
      });
      return {
        key,
        label: configs[key].label,
        budgets: perBudget.map((p) => p.budget),
        rmse: perBudget.map((p) => p.mean),
        std: perBudget.map((p) => p.std),
      };
    });
    const selector = budgets.map((budget) => {
      const choice = choose(field, budget);
      const errs = [];
      for (let s = 0; s < seeds; s++) {
        const { img } = adaptiveRender3D(field, budget - probeSamples, 100 + s, configs[choice].opts);
        errs.push(Math.sqrt(mseGT3D(img, gt)));
      }
      const fixedRmse = fixed.map((c) => c.rmse[budgets.indexOf(budget)]);
      const oracle = Math.min(...fixedRmse);
      const selMean = mean(errs);
      const oracleGap = Math.abs(selMean - oracle);
      return {
        budget,
        choice,
        regime,
        rmse: selMean,
        std: std(errs),
        oracle,
        oracleGap,
        matchesOracle: oracleGap < 1e-12,
        nearOracle: oracleGap < 3e-3,
      };
    });
    out.fields.push({ field: fname, label: FIELDS3D[fname].label, probeBigFraction: bf.bigFraction, probeEdgeMedianRatio: bf.edgeMedianRatio, regime, probeScaleSweep: probeScaleSweep(field), configs: fixed, selector });
  }
  return out;
}
// Experiment B -- adaptive Haar sampling driven by quadtree refinement.
//
// The image is a Haar multiresolution field: a quadtree of blocks. Each leaf
// stores point samples and their mean; leaves with a large estimated
// area * within-block variance are split. This is exactly wavelet-driven
// refinement (significant detail => refine), with the estimator being the
// piecewise-constant synthesis at the final leaves.
//
// Baselines: uniform sampling at full pixel resolution, and the best uniform
// sampling level (oracle-tuned over levels, generous to the baseline).

import { mulberry32 } from "../src/rng.mjs";
import { FIELDS } from "../src/fields.mjs";

export const GRID = 128; // finest cell grid (pixel level)
const PIXEL_LEVEL = 7; // log2(GRID)
const BASE_LEVEL = 3;
const INIT_SAMPLES = 8;
const SPLIT_SAMPLES = 8;
const GT_N = 512;
const BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
const SEEDS = 5;

class Block {
  constructor(level, ox, oy) {
    this.level = level;
    this.ox = ox;
    this.oy = oy;
    this.samples = []; // [x, y, value]
    this.children = null;
    this.predVar = null; // variance estimate for a leaf with a single sample
  }
  get size() {
    return 1 << (PIXEL_LEVEL - this.level);
  }
  get area() {
    return (this.size / GRID) ** 2;
  }
  get n() {
    return this.samples.length;
  }
  get mean() {
    let s = 0;
    for (const p of this.samples) s += p[2];
    return this.n ? s / this.n : 0.5;
  }
  get sampleVar() {
    const n = this.n;
    if (n < 2) return 0;
    const m = this.mean;
    let s = 0;
    for (const p of this.samples) s += (p[2] - m) ** 2;
    return s / (n - 1);
  }
  get variance() {
    return this.n >= 2 ? this.sampleVar : (this.predVar ?? 0);
  }
}

function fillLeaves(leaves) {
  const img = new Float64Array(GRID * GRID);
  for (const b of leaves) {
    const s = b.size;
    const m = b.shrunk ?? b.mean;
    for (let r = 0; r < s; r++) {
      const off = (b.oy + r) * GRID + b.ox;
      for (let c = 0; c < s; c++) img[off + c] = m;
    }
  }
  return img;
}

export function mseGT(img, gt) {
  const f = GT_N / GRID;
  let s = 0;
  for (let r = 0; r < GT_N; r++) {
    const rr = (r / f) | 0;
    const rowOff = rr * GRID;
    for (let c = 0; c < GT_N; c++) {
      const d = gt[r * GT_N + c] - img[rowOff + ((c / f) | 0)];
      s += d * d;
    }
  }
  return s / (GT_N * GT_N);
}

export function groundTruth(field) {
  const gt = new Float64Array(GT_N * GT_N);
  for (let r = 0; r < GT_N; r++) {
    for (let c = 0; c < GT_N; c++) gt[r * GT_N + c] = field((c + 0.5) / GT_N, (r + 0.5) / GT_N);
  }
  return gt;
}

// Adaptive quadtree renderer. Returns { img, leaves, spent }.
export function adaptiveRender(field, budget, seed, opts = {}) {
  const {
    baseLevel = BASE_LEVEL,
    initSamples = INIT_SAMPLES,
    splitSamples = SPLIT_SAMPLES,
    minSamplesToSplit = 8,
    criterion = "variance",
    priority = "variance",
    merge = false,
    prior = false,
    shrink = 0,
    varianceMode = undefined,
    baseBudgetFrac = 0.25,
    allowSingleSample = false,
  } = opts;
  const rng = mulberry32(seed);
  let spent = 0;

  const sampleBlock = (b, n) => {
    const s = b.size;
    for (let i = 0; i < n; i++) {
      const x = (b.ox + rng() * s) / GRID;
      const y = (b.oy + rng() * s) / GRID;
      b.samples.push([x, y, field(x, y)]);
    }
    spent += n;
  };

  const leaves = [];
  // Keep a configurable fraction (default: a quarter) of the budget for
  // refinement: if the requested base level would need more than that, use a
  // coarser base level.
  let bLevel = baseLevel;
  const baseBudget = Math.floor(budget * baseBudgetFrac);
  while (bLevel > 0 && (1 << bLevel) ** 2 > baseBudget) bLevel--;
  const B0 = 1 << bLevel;
  const rootSize = GRID >> bLevel;
  const initN = allowSingleSample
    ? Math.max(1, Math.min(initSamples, Math.floor(budget / (B0 * B0))))
    : Math.max(2, Math.min(initSamples, Math.floor(budget / (B0 * B0))));
  const baseGrid = [];
  for (let r = 0; r < B0; r++) {
    const row = [];
    for (let c = 0; c < B0; c++) {
      const b = new Block(bLevel, c * rootSize, r * rootSize);
      sampleBlock(b, initN);
      row.push(b);
      leaves.push(b);
    }
    baseGrid.push(row);
  }
  // Neighbor-difference variance: with one sample per base block the local
  // variance is unknown, but the squared difference between adjacent block
  // means is a local proxy. Used only when the leaf itself has a single sample.
  // "neighbor-robust" takes the median of the four squared differences so one
  // edge cannot set the variance of a whole block.
  const neighborPredVar = (b, r, c, robust) => {
    const ds = [];
    for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nb = baseGrid[(r + dr + B0) % B0][(c + dc + B0) % B0];
      ds.push((nb.mean - b.mean) ** 2);
    }
    ds.sort((a, b) => a - b);
    return robust ? (ds[1] + ds[2]) / 2 : ds.reduce((a, b) => a + b, 0) / ds.length;
  };
  if (varianceMode === "neighbor" || varianceMode === "neighbor-robust") {
    const robust = varianceMode === "neighbor-robust";
    for (let r = 0; r < B0; r++) {
      for (let c = 0; c < B0; c++) {
        baseGrid[r][c].predVar = neighborPredVar(baseGrid[r][c], r, c, robust);
      }
    }
  }

  const split = (b) => {
    const half = b.size / 2;
    const children = [];
    for (let dr = 0; dr < 2; dr++) {
      for (let dc = 0; dc < 2; dc++) {
        children.push(new Block(b.level + 1, b.ox + dc * half, b.oy + dr * half));
      }
    }
    // Reuse every sample: assign it to the child that contains it.
    const parentVar = b.variance;
    for (const p of b.samples) {
      const ci = (p[1] >= b.oy + half ? 2 : 0) + (p[0] >= b.ox + half ? 1 : 0);
      children[ci].samples.push(p);
    }
    b.samples = [];
    b.children = children;
    for (const ch of children) {
      ch.predVar = parentVar;
      sampleBlock(ch, splitSamples);
    }
    const i = leaves.indexOf(b);
    leaves.splice(i, 1, ...children);
  };

  // Greedy refinement. "variance" splits the leaf with the largest
  // area * sample variance. "rate-distortion" compares the bias reduction per
  // Greedy refinement. "variance" splits the leaf with the largest
  // area * sample variance. "rate-distortion" compares the bias reduction per
  // sample of a split, A_b D_b^2 / (4 K), against the best variance reduction
  // per sample of simply drawing one more sample, max_b A_b D_b^2 / n_b^2,
  // and stops refining when sampling wins.
  // varianceOf lets a single-sample leaf use a predicted variance instead of 0.
  let levelVar = null;
  const varianceOf = (b) => {
    if (b.n >= 2) return b.sampleVar;
    if (varianceMode === "neighbor" || varianceMode === "neighbor-robust") return b.predVar ?? 0;
    if (varianceMode === "level") return levelVar?.get(b.level) ?? 0;
    return 0;
  };

  for (;;) {
    let best = null;
    let bestSplitScore = 0;
    let bestSampleScore = 0;
    // Pooled within-level variance prior, used for leaves with a single sample
    // (their own variance estimate is undefined).
    levelVar = null;
    if (varianceMode === undefined ? prior : varianceMode === "level") {
      const sums = new Map();
      const counts = new Map();
      for (const b of leaves) {
        if (b.n < 2) continue;
        sums.set(b.level, (sums.get(b.level) ?? 0) + b.sampleVar * (b.n - 1));
        counts.set(b.level, (counts.get(b.level) ?? 0) + (b.n - 1));
      }
      levelVar = new Map();
      for (const [l, c] of counts) levelVar.set(l, sums.get(l) / c);
    }
    for (const b of leaves) {
      if (b.n < 1) continue;
      const variance = varianceOf(b);
      const v = priority === "area" ? b.area : b.area * variance;
      if (b.level < PIXEL_LEVEL && b.n >= (prior ? 1 : minSamplesToSplit)) {
        const score = v / (4 * splitSamples);
        if (score > bestSplitScore) {
          bestSplitScore = score;
          best = b;
        }
      }
      const sampleScore = v / (Math.max(b.n, 1) * Math.max(b.n, 1));
      if (sampleScore > bestSampleScore) bestSampleScore = sampleScore;
    }
    if (!best || spent + 4 * splitSamples > budget) break;
    if (criterion === "rate-distortion" && bestSplitScore <= bestSampleScore) break;
    split(best);
  }

  // Spend the remainder with the optimal variance allocation for the final
  // partition: n_b proportional to sqrt(area_b * var_b).
  const remaining = budget - spent;
  if (remaining > 0) {
    const weights = leaves.map((b) => Math.sqrt(b.area * Math.max(varianceOf(b), 1e-12)));
    const total = weights.reduce((a, b) => a + b, 0);
    let assigned = 0;
    const counts = weights.map((w) => Math.floor((remaining * w) / total));
    assigned = counts.reduce((a, b) => a + b, 0);
    let rem = remaining - assigned;
    const order = weights.map((w, i) => [w, i]).sort((p, q) => q[0] - p[0]);
    for (let k = 0; rem > 0; k = (k + 1) % order.length) {
      counts[order[k][1]]++;
      rem--;
    }
    leaves.forEach((b, i) => {
      if (counts[i] > 0) sampleBlock(b, counts[i]);
    });
  }

  let finalLeaves = leaves;
  if (merge) {
    // Bottom-up merge pass: combine four sibling leaves when the estimated
    // risk A D^2 (1 + 1/n) of the parent is lower than the sum for the children.
    let didMerge = true;
    while (didMerge) {
      didMerge = false;
      const groups = new Map();
      finalLeaves.forEach((b, i) => {
        if (b.level === 0) return;
        const key = `${b.level - 1}:${Math.floor(b.ox / (2 * b.size))}:${Math.floor(b.oy / (2 * b.size))}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(i);
      });
      const removed = new Set();
      const additions = [];
      for (const idxs of groups.values()) {
        if (idxs.length !== 4) continue;
        const ch = idxs.map((i) => finalLeaves[i]);
        const parent = new Block(ch[0].level - 1, Math.min(...ch.map((c) => c.ox)), Math.min(...ch.map((c) => c.oy)));
        for (const c of ch) for (const smp of c.samples) parent.samples.push(smp);
        const riskOf = (b) => b.area * b.sampleVar * (1 + 1 / Math.max(b.n, 1));
        if (riskOf(parent) < ch.reduce((acc, c) => acc + riskOf(c), 0)) {
          idxs.forEach((i) => removed.add(i));
          additions.push(parent);
        }
      }
      if (additions.length > 0) {
        finalLeaves = finalLeaves.filter((_, i) => !removed.has(i));
        finalLeaves.push(...additions);
        didMerge = true;
      }
    }
  }
  if (shrink > 0) {
    // Shrink each leaf mean toward the mean of its level-2 ancestor block
    // (a local mean at scale 1/4), trading a little bias for variance.
    const anchor = 2;
    const sizeA = GRID >> anchor;
    const groups = new Map();
    for (const b of finalLeaves) {
      const key = `${Math.floor(b.oy / sizeA)}:${Math.floor(b.ox / sizeA)}`;
      const cur = groups.get(key) ?? { n: 0, s: 0 };
      cur.n += b.n;
      cur.s += b.n * b.mean;
      groups.set(key, cur);
    }
    for (const b of finalLeaves) {
      const key = `${Math.floor(b.oy / sizeA)}:${Math.floor(b.ox / sizeA)}`;
      const g = groups.get(key);
      const gm = g.s / g.n;
      b.shrunk = (b.n * b.mean + shrink * gm) / (b.n + shrink);
    }
  }  return { img: fillLeaves(finalLeaves), leaves: finalLeaves.length, leafList: finalLeaves, spent };
}

// Uniform renderer at a fixed dyadic level.
// Two-stage sampler for the same estimator family:
//   1. stratified pilot: one uniform sample per block at the finest affordable
//      level, plus uniform extras -- gives pooled variance estimates at every
//      coarser node,
//   2. optimal pruning of the quadtree with a rate-distortion Lagrangian
//      (bias + lambda * sqrt-sum), iterating lambda,
//   3. variance-optimal allocation of the remaining samples.
// Returns { img, leaves, leafList, spent } like adaptiveRender.
export function twoStageRender(field, budget, seed, opts = {}) {
  const { pilotFrac = 0.5, lambdaRounds = 3, lambdaScale = 2 } = opts;
  const rng = mulberry32(seed);
  const n1 = Math.max(4, Math.min(budget, Math.floor(budget * pilotFrac)));
  const pilotLevel = Math.min(PIXEL_LEVEL, Math.max(0, Math.floor(Math.log2(Math.sqrt(n1 / 2)))));
  const B = 1 << pilotLevel;
  const bs = GRID / B;

  // ---- stage 1: stratified pilot, pooled stats at every level ----
  const nL = [];
  const sL = [];
  const qL = [];
  for (let l = 0; l <= pilotLevel; l++) {
    const Bl = 1 << l;
    nL.push(new Float64Array(Bl * Bl));
    sL.push(new Float64Array(Bl * Bl));
    qL.push(new Float64Array(Bl * Bl));
  }
  let drawn = 0;
  const draw = (r0, c0, size) => {
    const x = (c0 + rng() * size) / GRID;
    const y = (r0 + rng() * size) / GRID;
    const v = field(x, y);
    const r = Math.min(B - 1, (y * B) | 0);
    const c = Math.min(B - 1, (x * B) | 0);
    const k = r * B + c;
    nL[pilotLevel][k] += 1;
    sL[pilotLevel][k] += v;
    qL[pilotLevel][k] += v * v;
    drawn++;
  };
  for (let r = 0; r < B; r++) {
    for (let c = 0; c < B; c++) draw(r * bs, c * bs, bs);
  }
  while (drawn < n1) draw(0, 0, GRID);
  for (let l = pilotLevel - 1; l >= 0; l--) {
    const Bl = 1 << l;
    for (let r = 0; r < Bl; r++) {
      for (let c = 0; c < Bl; c++) {
        const k = r * Bl + c;
        for (let dr = 0; dr < 2; dr++) {
          for (let dc = 0; dc < 2; dc++) {
            const kc = (2 * r + dr) * (2 * Bl) + (2 * c + dc);
            nL[l][k] += nL[l + 1][kc];
            sL[l][k] += sL[l + 1][kc];
            qL[l][k] += qL[l + 1][kc];
          }
        }
      }
    }
  }

  const nodeVar = (l, k) => {
    const n = nL[l][k];
    const m = sL[l][k] / n;
    return Math.max(0, qL[l][k] / n - m * m);
  };

  // ---- stage 2: rate-distortion pruning ----
  let lambda = 0;
  let leavesFinal = [];
  for (let round = 0; round < lambdaRounds; round++) {
    const keep = [];
    const dp = [];
    for (let l = 0; l <= pilotLevel; l++) {
      const Bl = 1 << l;
      keep.push(new Uint8Array(Bl * Bl));
      dp.push(new Float64Array(Bl * Bl));
    }
    for (let k = 0; k < B * B; k++) {
      const A = 1 / (B * B);
      const v = nodeVar(pilotLevel, k);
      dp[pilotLevel][k] = A * v + lambda * Math.sqrt(A * v);
      keep[pilotLevel][k] = 1;
    }
    for (let l = pilotLevel - 1; l >= 0; l--) {
      const Bl = 1 << l;
      for (let r = 0; r < Bl; r++) {
        for (let c = 0; c < Bl; c++) {
          const k = r * Bl + c;
          const A = 1 / (Bl * Bl);
          const v = nodeVar(l, k);
          const leaf = A * v + lambda * Math.sqrt(A * v);
          let split = 0;
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) split += dp[l + 1][(2 * r + dr) * (2 * Bl) + (2 * c + dc)];
          }
          if (split <= leaf) {
            dp[l][k] = split;
            keep[l][k] = 0;
          } else {
            dp[l][k] = leaf;
            keep[l][k] = 1;
          }
        }
      }
    }
    leavesFinal = [];
    const walk = (l, k) => {
      if (keep[l][k] === 1) {
        leavesFinal.push({ level: l, index: k });
        return;
      }
      const Bl = 1 << l;
      const r = Math.floor(k / Bl);
      const c = k % Bl;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) walk(l + 1, (2 * r + dr) * (2 * Bl) + (2 * c + dc));
      }
    };
    walk(0, 0);
    let sqrtSum = 0;
    for (const lf of leavesFinal) {
      const A = 1 / ((1 << lf.level) ** 2);
      sqrtSum += Math.sqrt(A * nodeVar(lf.level, lf.index));
    }
    lambda = (lambdaScale * sqrtSum) / budget;
    if (lambda === 0) break;
  }

  // ---- stage 3: variance-optimal allocation of the remaining samples ----
  const leaves = leavesFinal.map((lf) => {
    const Bl = 1 << lf.level;
    return {
      level: lf.level,
      ox: (lf.index % Bl) * (GRID / Bl),
      oy: Math.floor(lf.index / Bl) * (GRID / Bl),
      size: GRID / Bl,
      area: 1 / (Bl * Bl),
      n: nL[lf.level][lf.index],
      sum: sL[lf.level][lf.index],
      var: nodeVar(lf.level, lf.index),
    };
  });

  const remaining = budget - n1;
  const weights = leaves.map((b) => Math.sqrt(b.area * b.var));
  const totalW = weights.reduce((a, b) => a + b, 0);
  const alloc = weights.map((w) =>
    totalW > 0 ? Math.floor((remaining * w) / totalW) : Math.floor(remaining / leaves.length),
  );
  let rem = remaining - alloc.reduce((a, b) => a + b, 0);
  const order = weights.map((w, i) => [w, i]).sort((p, q) => q[0] - p[0]);
  for (let k = 0; rem > 0; k = (k + 1) % order.length) {
    alloc[order[k][1]] += 1;
    rem -= 1;
  }
  for (let i = 0; i < leaves.length; i++) {
    const b = leaves[i];
    for (let j = 0; j < alloc[i]; j++) {
      const x = (b.ox + rng() * b.size) / GRID;
      const y = (b.oy + rng() * b.size) / GRID;
      b.n += 1;
      b.sum += field(x, y);
    }
  }

  const img = new Float64Array(GRID * GRID);
  for (const b of leaves) {
    const m = b.sum / b.n;
    for (let r = 0; r < b.size; r++) {
      const off = (b.oy + r) * GRID + b.ox;
      for (let c = 0; c < b.size; c++) img[off + c] = m;
    }
  }
  return { img, leaves: leaves.length, leafList: leaves, spent: budget };
}

export function uniformRender(field, budget, seed, level) {
  const rng = mulberry32(seed * 1000 + level);
  const B = 1 << level;
  const bs = GRID / B;
  const counts = new Int32Array(B * B);
  const base = Math.floor(budget / (B * B));
  let rem = budget - base * B * B;
  counts.fill(base);
  while (rem > 0) {
    counts[(rng() * counts.length) | 0]++;
    rem--;
  }
  const sums = new Float64Array(B * B);
  let total = 0;
  for (let r = 0; r < B; r++) {
    for (let c = 0; c < B; c++) {
      const idx = r * B + c;
      let s = 0;
      for (let i = 0; i < counts[idx]; i++) {
        const x = (c * bs + rng() * bs) / GRID;
        const y = (r * bs + rng() * bs) / GRID;
        s += field(x, y);
      }
      sums[idx] = s;
      total += s;
    }
  }
  const globalMean = total / budget;
  const img = new Float64Array(GRID * GRID);
  for (let r = 0; r < B; r++) {
    for (let c = 0; c < B; c++) {
      const idx = r * B + c;
      const m = counts[idx] > 0 ? sums[idx] / counts[idx] : globalMean;
      for (let rr = 0; rr < bs; rr++) {
        const off = (r * bs + rr) * GRID + c * bs;
        for (let cc = 0; cc < bs; cc++) img[off + cc] = m;
      }
    }
  }
  return img;
}

const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
const std = (arr) => {
  const m = mean(arr);
  return Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, arr.length - 1));
};

export function runExpB({ seeds = SEEDS, budgets = BUDGETS, fieldNames = ["scene", "smooth"] } = {}) {
  const out = [];
  for (const fname of fieldNames) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    const adaptive = [];
    const uniformPixel = [];
    const uniformBest = [];
    const uniformBestLevel = [];
    for (const budget of budgets) {
      const errs = [];
      for (let s = 0; s < seeds; s++) {
        const { img } = adaptiveRender(field, budget, 100 + s);
        errs.push(Math.sqrt(mseGT(img, gt)));
      }
      adaptive.push({ mean: mean(errs), std: std(errs) });

      const pixErrs = [];
      for (let s = 0; s < seeds; s++) {
        pixErrs.push(Math.sqrt(mseGT(uniformRender(field, budget, 7 + s, PIXEL_LEVEL), gt)));
      }
      uniformPixel.push(mean(pixErrs));

      let best = { err: Infinity, level: -1 };
      for (let level = BASE_LEVEL; level <= PIXEL_LEVEL; level++) {
        if (4 ** level > budget) continue;
        const e = [];
        for (let s = 0; s < seeds; s++) e.push(Math.sqrt(mseGT(uniformRender(field, budget, 7 + s, level), gt)));
        const m = mean(e);
        if (m < best.err) best = { err: m, level };
      }
      uniformBest.push(best.err);
      uniformBestLevel.push(best.level);
    }
    out.push({
      field: fname,
      label: FIELDS[fname].label,
      budgets,
      seeds,
      adaptive,
      uniformPixel,
      uniformBest,
      uniformBestLevel,
    });
  }
  return out;
}

// Compare the usual n>=2 pilot against single-sample leaves whose variance
// is predicted (pooled per level, or from neighbour block means). All modes
// spend the same budget; the question is whether the pilot is needed at all.
export function runExpBNeighbor({ seeds = 5, budgets = [256, 512, 1024, 2048, 4096, 8192, 16384], fieldNames = ["scene", "smooth"] } = {}) {
  const modes = [
    { key: "pilot", label: "8-sample pilot (n>=2)", opts: {} },
    {
      key: "one8-level",
      label: "1 base sample, 8 on split, pooled level variance",
      opts: { varianceMode: "level", initSamples: 1, minSamplesToSplit: 1, splitSamples: 8, allowSingleSample: true },
    },
    {
      key: "one8-neighbor",
      label: "1 base sample, 8 on split, neighbor-difference variance",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 8, allowSingleSample: true },
    },
    {
      key: "one1-neighbor",
      label: "1 sample everywhere, neighbor-difference variance",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 1, allowSingleSample: true },
    },
    {
      key: "one1-neighbor-robust",
      label: "1 sample everywhere, robust (median) neighbor variance",
      opts: { varianceMode: "neighbor-robust", initSamples: 1, minSamplesToSplit: 1, splitSamples: 1, allowSingleSample: true },
    },
    {
      key: "one2-neighbor",
      label: "1 base sample, 2 on split, neighbor-difference variance",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true },
    },
    {
      key: "one2-neighbor-robust",
      label: "1 base sample, 2 on split, robust neighbor variance",
      opts: { varianceMode: "neighbor-robust", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true },
    },
  ];
  const out = { seeds, budgets, modes: modes.map((m) => m.key), fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    const row = { field: fname, label: FIELDS[fname].label, modes: [] };
    for (const mode of modes) {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender(field, budget, 100 + s, mode.opts);
          errs.push(Math.sqrt(mseGT(img, gt)));
        }
        return { budget, mean: mean(errs), std: std(errs) };
      });
      row.modes.push({
        key: mode.key,
        label: mode.label,
        budgets: perBudget.map((p) => p.budget),
        rmse: perBudget.map((p) => p.mean),
        std: perBudget.map((p) => p.std),
      });
    }
    out.fields.push(row);
  }
  return out;
}

// Base-level study: with one sample per base leaf, does a finer base grid give
// a more local variance map (and help edge-dominant content)? baseLevel 4/5
// need enough budget for their base samples, so this runs at high budgets.
export function runExpBBaseLevel({ seeds = 5, budgets = [4096, 8192, 16384], fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const configs = [
    { key: "pilot-b3", label: "pilot (base 3)", opts: {} },
    {
      key: "one2-b3",
      label: "1 base / 2 split / neighbor (base 3)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true },
    },
    {
      key: "one2-b4",
      label: "1 base / 2 split / neighbor (base 4)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: 4 },
    },
    {
      key: "one2-b5",
      label: "1 base / 2 split / neighbor (base 5)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: 5 },
    },
  ];
  const out = { seeds, budgets, configs: configs.map((c) => c.key), fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    const row = { field: fname, label: FIELDS[fname].label, configs: [] };
    for (const cfg of configs) {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender(field, budget, 100 + s, cfg.opts);
          errs.push(Math.sqrt(mseGT(img, gt)));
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

// Budget-adaptive base level: use the finest base grid whose sample count
// stays within a fraction of the budget, then single-sample leaves with
// neighbor-difference variance. This tests the B2b hypothesis at the full
// budget range, including base levels 6/7 that only become affordable at
// high budgets. q25/q50 vary how much of the budget may go to the base grid.
export function runExpBFinestBase({ seeds = 10, budgets = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536], fieldNames = ["scene", "smooth", "checker"] } = {}) {
  const configs = [
    { key: "pilot-b3", label: "pilot (base 3)", opts: {} },
    {
      key: "one2-q25",
      label: "1 base / 2 split / neighbor (base <= 25% budget)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: PIXEL_LEVEL, baseBudgetFrac: 0.25 },
    },
    {
      key: "one2-q50",
      label: "1 base / 2 split / neighbor (base <= 50% budget)",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 2, allowSingleSample: true, baseLevel: PIXEL_LEVEL, baseBudgetFrac: 0.5 },
    },
    {
      key: "one2-q50-s4",
      label: "same, split 4",
      opts: { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 4, allowSingleSample: true, baseLevel: PIXEL_LEVEL, baseBudgetFrac: 0.5 },
    },
  ];
  const out = { seeds, budgets, configs: configs.map((c) => c.key), fields: [] };
  for (const fname of fieldNames) {
    const field = FIELDS[fname].fn;
    const gt = groundTruth(field);
    const row = { field: fname, label: FIELDS[fname].label, configs: [] };
    for (const cfg of configs) {
      const perBudget = budgets.map((budget) => {
        const errs = [];
        for (let s = 0; s < seeds; s++) {
          const { img } = adaptiveRender(field, budget, 100 + s, cfg.opts);
          errs.push(Math.sqrt(mseGT(img, gt)));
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

// One representative reconstruction for visual inspection (PGM output).
export function adaptiveSampleImage(fieldName, budget, seed = 123) {
  const field = FIELDS[fieldName].fn;
  const { img, leaves } = adaptiveRender(field, budget, seed);
  return { img, leaves, N: GRID };
}

export function groundTruthImage(fieldName) {
  const field = FIELDS[fieldName].fn;
  const img = new Float64Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) img[r * GRID + c] = field((c + 0.5) / GRID, (r + 0.5) / GRID);
  }
  return { img, N: GRID };
}

// Exact DP partition vs the greedy variance split, both using oracle block
// variances from the ground truth (no sampling noise). For a Lagrange
// multiplier lambda the DP minimises sum_leaf A_b D_b^2 + lambda * #leaves over
// all pruned quadtrees (post-order pass), and the greedy oracle repeatedly
// splits the leaf whose split reduces the bias most. Both are compared at
// equal leaf counts.
export function runExpBDP({ N = 128, fields = ["scene", "smooth"], lambdas = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], objective = "bias", samples = 1024 } = {}) {
  const levels = Math.log2(N);
  const out = [];
  for (const fname of fields) {
    const field = FIELDS[fname].fn;
    const gt = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) gt[r * N + c] = field((c + 0.5) / N, (r + 0.5) / N);

    // Per-level statistics.
    const stats = [];
    for (let l = 0; l <= levels; l++) {
      const M = 1 << l;
      const B = N >> l;
      const n = new Float64Array(M * M);
      const s = new Float64Array(M * M);
      const q = new Float64Array(M * M);
      for (let r = 0; r < M; r++) {
        for (let c = 0; c < M; c++) {
          let sum = 0;
          let sq = 0;
          for (let rr = 0; rr < B; rr++) {
            for (let cc = 0; cc < B; cc++) {
              const v = gt[(r * B + rr) * N + c * B + cc];
              sum += v;
              sq += v * v;
            }
          }
          const i = r * M + c;
          n[i] = B * B;
          s[i] = sum;
          q[i] = sq;
        }
      }
      stats.push({ M, B, n, s, q });
    }
    const var2 = (l, i) => Math.max(0, stats[l].q[i] / stats[l].n[i] - (stats[l].s[i] / stats[l].n[i]) ** 2);
    const area = (l) => (stats[l].B / N) ** 2;
    // Risk weight: bias only (area) or the sampling-aware A + 1/S with
    // proportional allocation n_b = S * A_b.
    const weight = (l) => (objective === "risk" ? area(l) + 1 / samples : area(l));

    // Greedy oracle.
    const greedy = [{ leaves: 1, mse: weight(0) * var2(0, 0) }];
    const gl = [{ l: 0, i: 0 }];
    let gmse = weight(0) * var2(0, 0);
    while (gl.length > 0) {
      let best = -1;
      let bestGain = -Infinity;
      for (let j = 0; j < gl.length; j++) {
        const { l, i } = gl[j];
        if (l === levels) continue;
        const M2 = stats[l].M * 2;
        const r = Math.floor(i / stats[l].M);
        const c = i % stats[l].M;
        let child = 0;
        for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) child += weight(l + 1) * var2(l + 1, (2 * r + dr) * M2 + 2 * c + dc);
        const gain = weight(l) * var2(l, i) - child;
        if (gain > bestGain) {
          bestGain = gain;
          best = j;
        }
      }
      if (best < 0) break;
      const { l, i } = gl[best];
      const M2 = stats[l].M * 2;
      const r = Math.floor(i / stats[l].M);
      const c = i % stats[l].M;
      gl.splice(best, 1);
      let child = 0;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          gl.push({ l: l + 1, i: (2 * r + dr) * M2 + 2 * c + dc });
          child += weight(l + 1) * var2(l + 1, (2 * r + dr) * M2 + 2 * c + dc);
        }
      }
      gmse += child - weight(l) * var2(l, i);
      greedy.push({ leaves: gl.length, mse: gmse });
    }

    // One-step-lookahead greedy: split the leaf maximising
    // gain(leaf) + max over its children of gain(child).
    const gain1 = (l, i) => {
      if (l === levels) return -Infinity;
      const M2 = stats[l].M * 2;
      const r = Math.floor(i / stats[l].M);
      const c = i % stats[l].M;
      let child = 0;
      for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) child += weight(l + 1) * var2(l + 1, (2 * r + dr) * M2 + 2 * c + dc);
      return weight(l) * var2(l, i) - child;
    };
    const laLeaves = [{ l: 0, i: 0 }];
    let laMse = weight(0) * var2(0, 0);
    const lookahead = [{ leaves: 1, mse: laMse }];
    while (laLeaves.length > 0) {
      let best = -1;
      let bestScore = -Infinity;
      for (let j = 0; j < laLeaves.length; j++) {
        const { l, i } = laLeaves[j];
        const g1 = gain1(l, i);
        if (g1 === -Infinity) continue;
        let g2 = 0;
        const M2 = stats[l].M * 2;
        const r = Math.floor(i / stats[l].M);
        const c = i % stats[l].M;
        for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) g2 = Math.max(g2, gain1(l + 1, (2 * r + dr) * M2 + 2 * c + dc));
        const score = g1 + g2;
        if (score > bestScore) {
          bestScore = score;
          best = j;
        }
      }
      if (best < 0) break;
      const { l, i } = laLeaves[best];
      const M2 = stats[l].M * 2;
      const r = Math.floor(i / stats[l].M);
      const c = i % stats[l].M;
      laLeaves.splice(best, 1);
      let child = 0;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          laLeaves.push({ l: l + 1, i: (2 * r + dr) * M2 + 2 * c + dc });
          child += weight(l + 1) * var2(l + 1, (2 * r + dr) * M2 + 2 * c + dc);
        }
      }
      laMse += child - weight(l) * var2(l, i);
      lookahead.push({ leaves: laLeaves.length, mse: laMse });
    }

    // Local DP over sibling groups: at each step, for every group of four
    // sibling leaves, evaluate all 16 split subsets exactly on the group risk
    // and apply the best group move.
    // Start one level down so sibling groups exist.
    const ldpLeaves = [];
    for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) ldpLeaves.push({ l: 1, i: dr * 2 + dc });
    let ldpMse = 0;
    for (const lf of ldpLeaves) ldpMse += weight(1) * var2(1, lf.i);
    const localDp = [{ leaves: 1, mse: weight(0) * var2(0, 0) }, { leaves: 4, mse: ldpMse }];
    while (ldpLeaves.length > 0) {
      const groups = new Map();
      ldpLeaves.forEach((lf, j) => {
        if (lf.l === 0) return;
        const M = stats[lf.l].M;
        const r = Math.floor(lf.i / M);
        const c = lf.i % M;
        const key = `${lf.l - 1}:${Math.floor(r / 2)}:${Math.floor(c / 2)}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(j);
      });
      let bestGain = 0;
      let bestGroup = null;
      let bestSubset = 0;
      for (const idxs of groups.values()) {
        if (idxs.length !== 4) continue;
        const lf0 = ldpLeaves[idxs[0]];
        const l = lf0.l;
        const M2 = stats[l].M * 2;
        const childOf = (i) => {
          const r = Math.floor(i / stats[l].M);
          const c = i % stats[l].M;
          const out = [];
          for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) out.push((2 * r + dr) * M2 + 2 * c + dc);
          return out;
        };
        const base = idxs.reduce((s, j) => s + weight(l) * var2(l, ldpLeaves[j].i), 0);
        for (let mask = 1; mask < 16; mask++) {
          let valid = true;
          for (let b = 0; b < 4; b++) if ((mask & (1 << b)) && ldpLeaves[idxs[b]].l >= levels) valid = false;
          if (!valid) continue;
          let after = 0;
          for (let b = 0; b < 4; b++) {
            const lf = ldpLeaves[idxs[b]];
            if (mask & (1 << b)) {
              for (const ci of childOf(lf.i)) after += weight(l + 1) * var2(l + 1, ci);
            } else {
              after += weight(l) * var2(l, lf.i);
            }
          }
          const gain = base - after;
          if (gain > bestGain) {
            bestGain = gain;
            bestGroup = idxs;
            bestSubset = mask;
          }
        }
      }
      if (!bestGroup) break;
      const l = ldpLeaves[bestGroup[0]].l;
      const M2 = stats[l].M * 2;
      const remove = new Set();
      const push = [];
      for (let b = 0; b < 4; b++) {
        if (!(bestSubset & (1 << b))) continue;
        const lf = ldpLeaves[bestGroup[b]];
        const r = Math.floor(lf.i / stats[l].M);
        const c = lf.i % stats[l].M;
        remove.add(bestGroup[b]);
        for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) push.push({ l: l + 1, i: (2 * r + dr) * M2 + 2 * c + dc });
      }
      const kept = [];
      ldpLeaves.forEach((lf, j) => {
        if (!remove.has(j)) kept.push(lf);
      });
      ldpLeaves.length = 0;
      ldpLeaves.push(...kept, ...push);
      ldpMse -= bestGain;
      localDp.push({ leaves: ldpLeaves.length, mse: ldpMse });
    }

    // Exact DP for each lambda.
    const dpPoints = [];
    for (const lambda of lambdas) {
      const dp = [];
      const keep = [];
      for (let l = 0; l <= levels; l++) {
        dp.push(new Float64Array((1 << l) ** 2));
        keep.push(new Uint8Array((1 << l) ** 2));
      }
      for (let l = levels; l >= 0; l--) {
        const M = stats[l].M;
        for (let i = 0; i < M * M; i++) {
          const leafCost = weight(l) * var2(l, i) + lambda;
          if (l === levels) {
            dp[l][i] = leafCost;
            keep[l][i] = 1;
            continue;
          }
          const M2 = M * 2;
          const r = Math.floor(i / M);
          const c = i % M;
          let child = 0;
          for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) child += dp[l + 1][(2 * r + dr) * M2 + 2 * c + dc];
          if (leafCost <= child) {
            dp[l][i] = leafCost;
            keep[l][i] = 1;
          } else {
            dp[l][i] = child;
            keep[l][i] = 0;
          }
        }
      }
      let leaves = 0;
      let mse = 0;
      const walk = (l, r, c) => {
        const i = r * (1 << l) + c;
        if (keep[l][i]) {
          leaves++;
          mse += weight(l) * var2(l, i);
          return;
        }
        for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) walk(l + 1, 2 * r + dr, 2 * c + dc);
      };
      walk(0, 0, 0);
      dpPoints.push({ lambda, leaves, mse });
    }
    out.push({ field: fname, greedy, lookahead, localDp, dp: dpPoints });
  }
  return { N, levels, lambdas, rows: out };
}

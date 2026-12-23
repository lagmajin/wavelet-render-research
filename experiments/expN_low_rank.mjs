// Experiment N -- Wavelet x Low Rank.
//
// At each wavelet subband the coefficients form a square matrix. Two ways to
// spend the same coefficient budget K:
//
//   M-term : keep the K largest detail coefficients across all subbands
//            (no structural assumption)
//   low-rank: keep rank r in the subband's SVD, A_r = A V_r V_r^T, at a cost
//            of r(2n+1) coefficients per subband (U, Sigma, V), allocated
//            greedily by singular-value energy per coefficient
//
// The approximation subband is always kept in full in both schemes. The
// comparison shows where low-rank structure beats pure sparsity: subbands
// with fast singular-value decay (smooth, correlated content) rather than
// isolated edges.

import { HAAR, D4, dwt2, idwt2, rankDetails, composeKept, approxMask, l2sq } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";
import { eigenSym } from "../src/linalg.mjs";

function gatherSubbands(coefs, N, levels) {
  const subs = [];
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    for (const [kind, r0, c0] of [
      ["v", half, 0],
      ["h", 0, half],
      ["d", half, half],
    ]) {
      subs.push({ lev, kind, r0, c0, size: half, m: extract(coefs, N, r0, c0, half) });
    }
  }
  const K = N >> levels;
  subs.push({ lev: levels, kind: "a", r0: 0, c0: 0, size: K, m: extract(coefs, N, 0, 0, K) });
  return subs;
}

function extract(coefs, N, r0, c0, size) {
  return Array.from({ length: size }, (_, i) =>
    Float64Array.from({ length: size }, (_, j) => coefs[(r0 + i) * N + c0 + j]),
  );
}

// SVD of a square matrix via the eigen-decomposition of A^T A.
function analyzeSubband(sub) {
  const n = sub.size;
  const A = sub.m;
  const G = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += A[k][i] * A[k][j];
      G[i][j] = s;
      G[j][i] = s;
    }
  }
  const { values, vectors } = eigenSym(G);
  const order = [...values.keys()].sort((a, b) => values[b] - values[a]);
  const sigma = order.map((i) => Math.sqrt(Math.max(0, values[i])));
  const modes = order.map((i) => vectors.map((row) => row[i]));
  return { ...sub, sigma, modes };
}

function reconstructSubband(sub, r) {
  const n = sub.size;
  const A = sub.m;
  const out = Array.from({ length: n }, () => new Float64Array(n));
  for (let j = 0; j < r; j++) {
    const v = sub.modes[j];
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += A[i][k] * v[k];
      w[i] = s;
    }
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) out[i][k] += w[i] * v[k];
  }
  return out;
}

function relError(rec, ref2) {
  let e = 0;
  for (let i = 0; i < rec.length; i++) e += (rec[i] - ref2[i]) ** 2;
  return Math.sqrt(e);
}

// Sorted |coefficients| of a square matrix, with positions.
function sortedAbsOf(A) {
  const n = A.length;
  const list = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) list.push({ v: Math.abs(A[i][j]), i, j, s: A[i][j] });
  list.sort((p, q) => q.v - p.v);
  return list;
}

const suffix = (arr, sq) => {
  const out = new Float64Array(arr.length + 1);
  for (let i = arr.length - 1; i >= 0; i--) out[i] = out[i + 1] + (sq ? arr[i] * arr[i] : arr[i]);
  return out;
};

// Hybrid allocation: each subband is either sparse (top m coefficients) or
// low-rank (rank r). Modes are chosen by comparing both error curves at the
// allocated cost, then the budget is re-allocated greedily by marginal gain
// per coefficient.
function hybridAllocate(subs, K) {
  const S = subs.length;
  const spErr = subs.map((s) => (s.kind === "a" ? null : suffix(s.sortedAbs.map((q) => q.v), true)));
  const lrErr = subs.map((s) => (s.kind === "a" ? null : suffix(s.sigma, true)));
  let modes = subs.map((s) => (s.kind === "a" ? "full" : "sparse"));

  const greedy = () => {
    const counts = new Array(S).fill(0);
    const costs = new Array(S).fill(0);
    let cost = 0;
    for (;;) {
      let best = -1;
      let bestGain = 0;
      let bestStep = 0;
      for (let s = 0; s < S; s++) {
        if (subs[s].kind === "a") continue;
        const mode = modes[s];
        const maxCount = mode === "sparse" ? subs[s].sortedAbs.length : subs[s].size;
        if (counts[s] >= maxCount) continue;
        const step = mode === "sparse" ? 1 : 2 * subs[s].size + 1;
        if (cost + step > K) continue;
        const gain = (mode === "sparse" ? subs[s].sortedAbs[counts[s]].v ** 2 : subs[s].sigma[counts[s]] ** 2) / step;
        if (gain > bestGain) {
          bestGain = gain;
          best = s;
          bestStep = step;
        }
      }
      if (best < 0) break;
      counts[best]++;
      costs[best] += bestStep;
      cost += bestStep;
    }
    return { counts, costs, cost };
  };

  let state = greedy();
  for (let round = 0; round < 2; round++) {
    let changed = false;
    const next = [...modes];
    for (let s = 0; s < S; s++) {
      if (subs[s].kind === "a") continue;
      const c = state.costs[s];
      const n = subs[s].size;
      const rank = Math.min(n, Math.floor(c / (2 * n + 1)));
      const sp = spErr[s][state.counts[s]];
      const lr = lrErr[s][rank];
      if (modes[s] === "sparse" && lr < sp * 0.9) {
        next[s] = "lowrank";
        changed = true;
      } else if (modes[s] === "lowrank" && sp < lr * 0.9) {
        next[s] = "sparse";
        changed = true;
      }
    }
    modes = next;
    state = greedy();
    if (!changed) break;
  }
  return { ...state, modes };
}

// Block low-rank (H-matrix style): each subband is split into b x b blocks and
// every block gets its own SVD. One rank then costs 2*min(h,w)+1 coefficients
// instead of 2n+1, which is the main handicap of full-subband low rank.
function blockAnalyze(A, b) {
  const n = A.length;
  const blocks = [];
  for (let r0 = 0; r0 < n; r0 += b) {
    for (let c0 = 0; c0 < n; c0 += b) {
      const h = Math.min(b, n - r0);
      const w = Math.min(b, n - c0);
      const M = Array.from({ length: h }, (_, i) => Float64Array.from({ length: w }, (_, j) => A[r0 + i][c0 + j]));
      let sigma;
      let modes;
      let side;
      if (w <= h) {
        const G = Array.from({ length: w }, () => new Float64Array(w));
        for (let i = 0; i < w; i++) {
          for (let j = i; j < w; j++) {
            let s = 0;
            for (let k = 0; k < h; k++) s += M[k][i] * M[k][j];
            G[i][j] = s;
            G[j][i] = s;
          }
        }
        const { values, vectors } = eigenSym(G);
        const order = [...values.keys()].sort((a, bb) => values[bb] - values[a]);
        sigma = order.map((i) => Math.sqrt(Math.max(0, values[i])));
        modes = order.map((i) => vectors.map((row) => row[i]));
        side = "right";
      } else {
        const G = Array.from({ length: h }, () => new Float64Array(h));
        for (let i = 0; i < h; i++) {
          for (let j = i; j < h; j++) {
            let s = 0;
            for (let k = 0; k < w; k++) s += M[i][k] * M[j][k];
            G[i][j] = s;
            G[j][i] = s;
          }
        }
        const { values, vectors } = eigenSym(G);
        const order = [...values.keys()].sort((a, bb) => values[bb] - values[a]);
        sigma = order.map((i) => Math.sqrt(Math.max(0, values[i])));
        modes = order.map((i) => vectors.map((row) => row[i]));
        side = "left";
      }
      blocks.push({ r0, c0, h, w, M, sigma, modes, side });
    }
  }
  return blocks;
}

function blockReconstructInto(bl, r, out) {
  for (let m = 0; m < r; m++) {
    const v = bl.modes[m];
    if (bl.side === "right") {
      const wv = new Float64Array(bl.h);
      for (let i = 0; i < bl.h; i++) {
        let s = 0;
        for (let j = 0; j < bl.w; j++) s += bl.M[i][j] * v[j];
        wv[i] = s;
      }
      for (let i = 0; i < bl.h; i++) for (let j = 0; j < bl.w; j++) out[bl.r0 + i][bl.c0 + j] += wv[i] * v[j];
    } else {
      const wv = new Float64Array(bl.w);
      for (let j = 0; j < bl.w; j++) {
        let s = 0;
        for (let i = 0; i < bl.h; i++) s += bl.M[i][j] * v[i];
        wv[j] = s;
      }
      for (let i = 0; i < bl.h; i++) for (let j = 0; j < bl.w; j++) out[bl.r0 + i][bl.c0 + j] += v[i] * wv[j];
    }
  }
}

// Greedy rank allocation across blocks of one subband (or of a set) by
// singular-value energy per coefficient.
function allocateBlocks(blockData, budget) {
  const chosen = blockData.map((bl) => (bl ? bl.map(() => 0) : []));
  let cost = 0;
  for (;;) {
    let bestS = -1;
    let bestB = -1;
    let bestStep = 0;
    let bestScore = 0;
    for (let s = 0; s < blockData.length; s++) {
      if (!blockData[s]) continue;
      for (let bi = 0; bi < blockData[s].length; bi++) {
        const bl = blockData[s][bi];
        const rr = chosen[s][bi];
        if (rr >= bl.sigma.length) continue;
        const step = 2 * Math.min(bl.h, bl.w) + 1;
        if (cost + step > budget) continue;
        const score = bl.sigma[rr] ** 2 / step;
        if (score > bestScore) {
          bestScore = score;
          bestS = s;
          bestB = bi;
          bestStep = step;
        }
      }
    }
    if (bestS < 0) break;
    chosen[bestS][bestB]++;
    cost += bestStep;
  }
  return { chosen, cost };
}

function reconstructBlocks(blockData, chosen, N, out) {
  for (let s = 0; s < blockData.length; s++) {
    if (!blockData[s]) continue;
    const mat = Array.from({ length: out[s].size }, () => new Float64Array(out[s].size));
    for (let bi = 0; bi < blockData[s].length; bi++) blockReconstructInto(blockData[s][bi], chosen[s][bi], mat);
    for (let i = 0; i < out[s].size; i++) {
      for (let j = 0; j < out[s].size; j++) out[s].coefs[(out[s].r0 + i) * N + out[s].c0 + j] += mat[i][j];
    }
  }
}

function hybridReconstruct(state, subs, N, levels, h) {
  const coefs = new Float64Array(N * N);
  for (let s = 0; s < subs.length; s++) {
    const sub = subs[s];
    if (sub.kind === "a") {
      for (let i = 0; i < sub.size; i++) for (let j = 0; j < sub.size; j++) coefs[(sub.r0 + i) * N + sub.c0 + j] = sub.m[i][j];
      continue;
    }
    if (state.modes[s] === "sparse") {
      const m = state.counts[s];
      for (let k = 0; k < m; k++) {
        const q = sub.sortedAbs[k];
        coefs[(sub.r0 + q.i) * N + sub.c0 + q.j] = q.s;
      }
    } else {
      const r = state.counts[s];
      const A = reconstructSubband(sub, r);
      for (let i = 0; i < sub.size; i++) for (let j = 0; j < sub.size; j++) coefs[(sub.r0 + i) * N + sub.c0 + j] = A[i][j];
    }
  }
  return idwt2(coefs, N, levels, h);
}

export function runExpN({ N = 128, levels = 4, budgets = [32, 64, 128, 256, 512, 1024, 2048] } = {}) {
  const rows = [];
  for (const [fname, field] of Object.entries(FIELDS).slice(0, 2)) {
    const img = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) img[r * N + c] = field.fn((c + 0.5) / N, (r + 0.5) / N);
    const energy = l2sq(img);
    for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);
      const ranked = rankDetails(coefs, N, levels);
      const mask = approxMask(N, levels);
      const subs = gatherSubbands(coefs, N, levels).map((s) => (s.kind === "a" ? s : { ...analyzeSubband(s), sortedAbs: sortedAbsOf(s.m) }));
      const blockSize = 8;
      const blockData = subs.map((s) => (s.kind === "a" ? null : blockAnalyze(s.m, blockSize)));

      for (const K of budgets) {
        // ---- M-term ----
        const recM = idwt2(composeKept(coefs, N, levels, ranked, K), N, levels, bank.h);
        const mTerm = relError(recM, img) / Math.sqrt(energy);

        // ---- low-rank allocation ----
        const ranks = new Array(subs.length).fill(0);
        let cost = 0;
        for (;;) {
          let best = -1;
          let bestGain = 0;
          for (let s = 0; s < subs.length; s++) {
            const sub = subs[s];
            if (sub.kind === "a" || ranks[s] >= sub.size) continue;
            const gain = sub.sigma[ranks[s]] ** 2 / (2 * sub.size + 1);
            if (gain > bestGain) {
              bestGain = gain;
              best = s;
            }
          }
          if (best < 0 || cost + (2 * subs[best].size + 1) > K) break;
          ranks[best]++;
          cost += 2 * subs[best].size + 1;
        }
        const recCoefs = new Float64Array(N * N);
        for (let i = 0; i < recCoefs.length; i++) if (mask[i]) recCoefs[i] = coefs[i];
        for (let s = 0; s < subs.length; s++) {
          const sub = subs[s];
          if (sub.kind === "a") continue;
          const approxM = reconstructSubband(sub, ranks[s]);
          for (let i = 0; i < sub.size; i++) {
            for (let j = 0; j < sub.size; j++) recCoefs[(sub.r0 + i) * N + sub.c0 + j] = approxM[i][j];
          }
        }
        const recL = idwt2(recCoefs, N, levels, bank.h);
        const lowRank = relError(recL, img) / Math.sqrt(energy);

        const hybridState = hybridAllocate(subs, K);
        const hybrid = relError(hybridReconstruct(hybridState, subs, N, levels, bank.h), img) / Math.sqrt(energy);

        // ---- block low-rank (H-matrix style) ----
        const chosen = blockData.map((bl) => (bl ? bl.map(() => 0) : null));
        let blockCost = 0;
        for (;;) {
          let bestS = -1;
          let bestB = -1;
          let bestStep = 0;
          let bestScore = 0;
          for (let s = 0; s < subs.length; s++) {
            if (!blockData[s]) continue;
            for (let bi = 0; bi < blockData[s].length; bi++) {
              const bl = blockData[s][bi];
              const rr = chosen[s][bi];
              if (rr >= bl.sigma.length) continue;
              const step = 2 * Math.min(bl.h, bl.w) + 1;
              if (blockCost + step > K) continue;
              const score = bl.sigma[rr] ** 2 / step;
              if (score > bestScore) {
                bestScore = score;
                bestS = s;
                bestB = bi;
                bestStep = step;
              }
            }
          }
          if (bestS < 0) break;
          chosen[bestS][bestB]++;
          blockCost += bestStep;
        }
        const blockMats = subs.map((s) => (s.kind === "a" ? s.m : Array.from({ length: s.size }, () => new Float64Array(s.size))));
        for (let s = 0; s < subs.length; s++) {
          if (!blockData[s]) continue;
          for (let bi = 0; bi < blockData[s].length; bi++) blockReconstructInto(blockData[s][bi], chosen[s][bi], blockMats[s]);
        }
        const coefsB = new Float64Array(N * N);
        for (let i = 0; i < coefsB.length; i++) if (mask[i]) coefsB[i] = coefs[i];
        for (let s = 0; s < subs.length; s++) {
          const sub = subs[s];
          for (let i = 0; i < sub.size; i++) for (let j = 0; j < sub.size; j++) coefsB[(sub.r0 + i) * N + sub.c0 + j] = blockMats[s][i][j];
        }
        const blockLowRank = relError(idwt2(coefsB, N, levels, bank.h), img) / Math.sqrt(energy);

        // ---- residual hybrid: sparse first, block low-rank on the residual ----
        let residualHybrid = Infinity;
        for (const alpha of [0.25, 0.5, 0.75]) {
          const Mt = Math.round(alpha * K);
          const base = composeKept(coefs, N, levels, ranked, Mt);
          const residual = Float64Array.from(coefs, (v, i) => v - base[i]);
          const rsubs = gatherSubbands(residual, N, levels).map((s) => (s.kind === "a" ? s : { ...s, blockData: blockAnalyze(s.m, blockSize) }));
          const { chosen } = allocateBlocks(rsubs.map((s) => s.blockData), K - Mt);
          const coefsR = Float64Array.from(base);
          for (let s = 0; s < rsubs.length; s++) {
            const sub = rsubs[s];
            if (sub.kind === "a") {
              for (let i = 0; i < sub.size; i++) for (let j = 0; j < sub.size; j++) coefsR[(sub.r0 + i) * N + sub.c0 + j] += sub.m[i][j];
              continue;
            }
            const mat = Array.from({ length: sub.size }, () => new Float64Array(sub.size));
            for (let bi = 0; bi < sub.blockData.length; bi++) blockReconstructInto(sub.blockData[bi], chosen[s][bi], mat);
            for (let i = 0; i < sub.size; i++) for (let j = 0; j < sub.size; j++) coefsR[(sub.r0 + i) * N + sub.c0 + j] += mat[i][j];
          }
          residualHybrid = Math.min(residualHybrid, relError(idwt2(coefsR, N, levels, bank.h), img) / Math.sqrt(energy));
        }

        rows.push({
          field: fname,
          bank: bankName,
          budget: K,
          mTerm,
          lowRank,
          hybrid,
          blockLowRank,
          residualHybrid,
          blockCost,
          lowRankCost: cost,
          hybridCost: hybridState.cost,
          hybridModes: hybridState.modes,
          ranks: ranks.slice(),
        });
      }
    }
  }
  return { N, levels, budgets, rows };
}

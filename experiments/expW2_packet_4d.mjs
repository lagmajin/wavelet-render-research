// Experiment W2 -- wavelet packet best basis in 4D (light field).
//
// Same Lagrangian best-basis DP as experiment W but on the 4D light field:
// each node is either kept (cost sum min(c^2, tau)) or expanded into its
// 2^4 children after a one-level Haar transform along every axis. Compared
// with the standard 4D multilevel Haar M-term approximation at equal kept
// coefficient counts.

import { HAAR, dwt1 } from "../src/wavelets.mjs";
import { mwtND as mwtND_ } from "../src/wavelets_nd.mjs";
import { sceneField } from "../src/fields.mjs";

const frac = (v) => v - Math.floor(v);

const stridesOf = (dims) => {
  const st = new Array(dims.length);
  st[dims.length - 1] = 1;
  for (let i = dims.length - 2; i >= 0; i--) st[i] = st[i + 1] * dims[i + 1];
  return st;
};

// One-level Haar transform along every axis whose size is >= 2.
function packetLevel(data, dims) {
  let cur = Float64Array.from(data);
  let cd = [...dims];
  for (let axis = 0; axis < dims.length; axis++) {
    const D = cd[axis];
    if (D < 2) continue;
    const st = stridesOf(cd);
    const out = Float64Array.from(cur);
    const line = new Float64Array(D);
    const others = cd.map((_, a) => a).filter((a) => a !== axis);
    const idx = new Array(others.length).fill(0);
    const total = others.reduce((p, a) => p * cd[a], 1);
    for (let it = 0; it < total; it++) {
      let base = 0;
      for (let j = 0; j < others.length; j++) base += idx[j] * st[others[j]];
      for (let k = 0; k < D; k++) line[k] = cur[base + k * st[axis]];
      const { a, d } = dwt1(line, HAAR.h);
      for (let k = 0; k < D / 2; k++) {
        out[base + k * st[axis]] = a[k];
        out[base + (D / 2 + k) * st[axis]] = d[k];
      }
      for (let j = others.length - 1; j >= 0; j--) {
        idx[j]++;
        if (idx[j] < cd[others[j]]) break;
        idx[j] = 0;
      }
    }
    cur = out;
  }
  return cur;
}

function extractChild(coef, dims, offs, childDims) {
  const cd = childDims;
  const stP = stridesOf(dims);
  const n = cd.reduce((a, b) => a * b, 1);
  const out = new Float64Array(n);
  const idx = new Array(cd.length).fill(0);
  for (let it = 0; it < n; it++) {
    let pIdx = 0;
    for (let ax = 0; ax < cd.length; ax++) pIdx += (offs[ax] * cd[ax] + idx[ax]) * stP[ax];
    out[it] = coef[pIdx];
    for (let ax = cd.length - 1; ax >= 0; ax--) {
      idx[ax]++;
      if (idx[ax] < cd[ax]) break;
      idx[ax] = 0;
    }
  }
  return out;
}

function bestBasis(d, dm, tau) {
  // Keep distortion separate to avoid cancellation in cost - tau * kept.
  let stopError2 = 0;
  let stopCost = 0;
  let stopKept = 0;
  for (const v of d) {
    const c2 = v * v;
    stopCost += Math.min(c2, tau);
    if (c2 > tau) stopKept++;
    else stopError2 += c2;
  }
  const splitAxes = dm.map((x) => x >= 2);
  if (!splitAxes.some(Boolean)) return { cost: stopCost, kept: stopKept, error2: stopError2 };
  const coef = packetLevel(d, dm);
  const childDims = dm.map((x) => (x >= 2 ? x / 2 : 1));
  const bits = dm.map((x) => (x >= 2 ? 2 : 1));
  const total = bits.reduce((a, b) => a * b, 1);
  let childError2 = 0;
  let childCost = 0;
  let childKept = 0;
  for (let idx = 0; idx < total; idx++) {
    const offs = new Array(dm.length).fill(0);
    let rem = idx;
    for (let ax = 0; ax < dm.length; ax++) {
      offs[ax] = rem % bits[ax];
      rem = Math.floor(rem / bits[ax]);
    }
    const res = bestBasis(extractChild(coef, dm, offs, childDims), childDims, tau);
    childCost += res.cost;
    childError2 += res.error2;
    childKept += res.kept;
  }
  return childCost <= stopCost ? { cost: childCost, kept: childKept, error2: childError2 } : { cost: stopCost, kept: stopKept, error2: stopError2 };
}

export function runExpW4D({ dims = [32, 32, 16, 16], taus = [1e-2, 1e-3, 1e-4] } = {}) {
  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const data = new Float64Array(total);
  for (let i0 = 0; i0 < D0; i0++) {
    for (let i1 = 0; i1 < D1; i1++) {
      for (let i2 = 0; i2 < D2; i2++) {
        for (let i3 = 0; i3 < D3; i3++) {
          const s = (i0 + 0.5) / D0;
          const t = (i1 + 0.5) / D1;
          const u = (i2 + 0.5) / D2;
          const v = (i3 + 0.5) / D3;
          data[((i0 * D1 + i1) * D2 + i2) * D3 + i3] = sceneField(frac(s + 0.5 * u), frac(t + 0.5 * v));
        }
      }
    }
  }
  const std = mwtND_(data, dims, HAAR.h);
  const sorted = Array.from(std).map((v) => v * v).sort((a, b) => b - a);
  const suffix = new Float64Array(sorted.length + 1);
  for (let i = sorted.length - 1; i >= 0; i--) suffix[i] = suffix[i + 1] + sorted[i];
  const rows = [];
  for (const tau of taus) {
    const bb = bestBasis(data, dims, tau);
    rows.push({ tau, kept: bb.kept, bestBasisCost: bb.cost, bestBasisError2: bb.error2, standardError2: suffix[Math.min(bb.kept, sorted.length)], gain: suffix[Math.min(bb.kept, sorted.length)] / Math.max(bb.error2, 1e-30) });
  }
  return { dims, rows };
}
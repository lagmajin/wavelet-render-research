// Separable multidimensional transforms built from the 1D filter bank.
// Data is stored row-major as a flat Float64Array with `dims`.

import { dwt1, idwt1 } from "./wavelets.mjs";

// Full 1D multilevel transform; the coarsest approximation ends up at index 0.
export function mwtLineFull(x, h) {
  const out = Float64Array.from(x);
  const N = out.length;
  for (let lev = 0; (1 << lev) < N; lev++) {
    const M = N >> lev;
    const { a, d } = dwt1(out.subarray(0, M), h);
    out.set(a, 0);
    out.set(d, M >> 1);
  }
  return out;
}

export function imwtLineFull(x, h) {
  const out = Float64Array.from(x);
  const N = out.length;
  const maxLevels = Math.log2(N);
  for (let lev = maxLevels - 1; lev >= 0; lev--) {
    const M = N >> lev;
    const half = M >> 1;
    const rec = idwt1(out.subarray(0, half), out.subarray(half, M), h);
    out.set(rec, 0);
  }
  return out;
}

function stridesOf(dims) {
  const st = new Array(dims.length);
  st[dims.length - 1] = 1;
  for (let i = dims.length - 2; i >= 0; i--) st[i] = st[i + 1] * dims[i + 1];
  return st;
}

function applyAxis(out, dims, axis, transform) {
  const st = stridesOf(dims);
  const Da = dims[axis];
  const line = new Float64Array(Da);
  const others = dims.map((_, a) => a).filter((a) => a !== axis);
  const idx = new Array(others.length).fill(0);
  const total = others.reduce((p, a) => p * dims[a], 1);
  for (let it = 0; it < total; it++) {
    let base = 0;
    for (let j = 0; j < others.length; j++) base += idx[j] * st[others[j]];
    for (let k = 0; k < Da; k++) line[k] = out[base + k * st[axis]];
    const t = transform(line);
    for (let k = 0; k < Da; k++) out[base + k * st[axis]] = t[k];
    for (let j = others.length - 1; j >= 0; j--) {
      idx[j]++;
      if (idx[j] < dims[others[j]]) break;
      idx[j] = 0;
    }
  }
}

export function mwtND(data, dims, h) {
  const out = Float64Array.from(data);
  for (let axis = 0; axis < dims.length; axis++) applyAxis(out, dims, axis, (line) => mwtLineFull(line, h));
  return out;
}

export function imwtND(data, dims, h) {
  const out = Float64Array.from(data);
  for (let axis = dims.length - 1; axis >= 0; axis--) applyAxis(out, dims, axis, (line) => imwtLineFull(line, h));
  return out;
}

// Backwards-compatible 4D aliases (experiment F).
export const mwt4 = mwtND;
export const imwt4 = imwtND;

// Separable multidimensional transforms built from the 1D filter bank.
// A 4D tensor is stored row-major as a flat Float64Array with `dims`.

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

function strides4(dims) {
  return [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1];
}

function applyAxis4(out, dims, axis, transform) {
  const st = strides4(dims);
  const Da = dims[axis];
  const line = new Float64Array(Da);
  const others = [0, 1, 2, 3].filter((a) => a !== axis);
  const [a1, a2, a3] = others;
  for (let i1 = 0; i1 < dims[a1]; i1++) {
    for (let i2 = 0; i2 < dims[a2]; i2++) {
      for (let i3 = 0; i3 < dims[a3]; i3++) {
        const base = i1 * st[a1] + i2 * st[a2] + i3 * st[a3];
        for (let k = 0; k < Da; k++) line[k] = out[base + k * st[axis]];
        const t = transform(line);
        for (let k = 0; k < Da; k++) out[base + k * st[axis]] = t[k];
      }
    }
  }
}

export function mwt4(data, dims, h) {
  const out = Float64Array.from(data);
  for (let axis = 0; axis < 4; axis++) applyAxis4(out, dims, axis, (line) => mwtLineFull(line, h));
  return out;
}

export function imwt4(data, dims, h) {
  const out = Float64Array.from(data);
  for (let axis = 3; axis >= 0; axis--) applyAxis4(out, dims, axis, (line) => imwtLineFull(line, h));
  return out;
}

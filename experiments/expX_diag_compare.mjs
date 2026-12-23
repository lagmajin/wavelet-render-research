// Compares the closed-form exact Haar diagonal with the probe approximation
// (exact constant-operator class values scaled by the local average of the
// coefficient field), quantifying how good the cheap approximation is.
//
// Usage: node experiments/expX_diag_compare.mjs

import { exactHaarDiagonal3 } from "./expR_poisson3d.mjs";
import { mwtND, imwtND } from "../src/wavelets_nd.mjs";
import { HAAR } from "../src/wavelets.mjs";

const TAU = 2 * Math.PI;

function makeFaces(N, aFn) {
  const ax = new Float64Array(N * N * N);
  const ay = new Float64Array(N * N * N);
  const az = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const i = (k * N + r) * N + c;
        const a = aFn((c + 0.5) / N, (r + 0.5) / N, (k + 0.5) / N);
        ax[i] = 0.5 * (a + aFn(((c + 1) % N + 0.5) / N, (r + 0.5) / N, (k + 0.5) / N));
        ay[i] = 0.5 * (a + aFn((c + 0.5) / N, ((r + 1) % N + 0.5) / N, (k + 0.5) / N));
        az[i] = 0.5 * (a + aFn((c + 0.5) / N, (r + 0.5) / N, ((k + 1) % N + 0.5) / N));
      }
    }
  }
  return { ax, ay, az, a: Float64Array.from({ length: N * N * N }, (_, i) => aFn((i % N + 0.5) / N, (Math.floor(i / N) % N + 0.5) / N, (Math.floor(i / (N * N)) + 0.5) / N)) };
}

function probeDiagonal(N, ax, ay, az, aImg) {
  const dims = [N, N, N];
  const constAhat = (v) => mwtND(applyConst(imwtND(v, dims, HAAR.h), N), dims, HAAR.h);
  const applyConst = (u, N) => {
    const out = new Float64Array(u.length);
    for (let k = 0; k < N; k++) for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const i = (k * N + r) * N + c;
      out[i] = 6 * u[i]
        - u[(k * N + r) * N + ((c - 1 + N) % N)] - u[(k * N + r) * N + ((c + 1) % N)]
        - u[(k * N + ((r - 1 + N) % N)) * N + c] - u[(k * N + ((r + 1) % N)) * N + c]
        - u[(((k - 1 + N) % N) * N + r) * N + c] - u[(((k + 1) % N) * N + r) * N + c];
    }
    return out;
  };
  const dg = new Float64Array(N * N * N);
  const levels = Math.log2(N);
  const probe = (idx) => { const e = new Float64Array(N * N * N); e[idx] = 1; return constAhat(e)[idx]; };
  for (let L = 0; L < levels; L++) {
    const ML = N >> L;
    const half = ML >> 1;
    const s = 2 ** (L + 1);
    const offs = [];
    for (let dk = 0; dk < 2; dk++) for (let dr = 0; dr < 2; dr++) for (let dc = 0; dc < 2; dc++) {
      if (!dk && !dr && !dc) continue;
      offs.push({ dk, dr, dc, val: probe(((dk ? half : 0) * N + (dr ? half : 0)) * N + (dc ? half : 0)) });
    }
    for (let k = 0; k < ML; k++) for (let r = 0; r < ML; r++) for (let c = 0; c < ML; c++) {
      const dk = k >= half ? 1 : 0, dr = r >= half ? 1 : 0, dc = c >= half ? 1 : 0;
      if (!dk && !dr && !dc) continue;
      const o = offs.find((q) => q.dk === dk && q.dr === dr && q.dc === dc);
      let sa = 0, cnt = 0;
      for (let kk = 0; kk < s; kk++) for (let rr = 0; rr < s; rr++) for (let cc = 0; cc < s; cc++) {
        sa += aImg[(((k * s + kk) % N) * N + ((r * s + rr) % N)) * N + ((c * s + cc) % N)];
        cnt++;
      }
      dg[(k * N + r) * N + c] = o.val * (sa / cnt);
    }
  }
  const K = N >> levels;
  const dApp = probe(0);
  let sa = 0, cnt = 0;
  for (let k = 0; k < K; k++) for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) { sa += aImg[(k * N + r) * N + c]; cnt++; }
  for (let k = 0; k < K; k++) for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) dg[(k * N + r) * N + c] = dApp * (sa / cnt);
  return dg;
}

const aFn = (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
for (const N of [16, 32]) {
  const { ax, ay, az, a } = makeFaces(N, aFn);
  const exact = exactHaarDiagonal3(N, ax, ay, az);
  const probe = probeDiagonal(N, ax, ay, az, a);
  let maxRel = 0;
  let sumExact = 0;
  let sumProbe = 0;
  for (let i = 0; i < exact.length; i++) {
    sumExact += exact[i];
    sumProbe += probe[i];
    if (Math.abs(exact[i]) > 1e-8) maxRel = Math.max(maxRel, Math.abs(exact[i] - probe[i]) / Math.abs(exact[i]));
  }
  console.log(`N=${N}: max relative difference ${maxRel.toExponential(2)}, sum ratio ${(sumProbe / sumExact).toFixed(4)}`);
}

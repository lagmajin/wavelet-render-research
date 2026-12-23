// Explicit check of the y-only Galerkin assembly:
//   P (fine x coarse), R (coarse x fine), A (fine x fine) are built densely,
//   A_c = R A P is compared entrywise with the recursive chain.apply(1).
// Also checks R == 0.5 P^T and A == A^T, which together would force A_c to be
// symmetric.
//
// Usage: node experiments/expY_galerkin_explicit.mjs

import { restrictYZ, prolongYZ, applyADims } from "./expR_poisson3d.mjs";

const N = 8;
const ax = 1e-3;
const ay = 1;
const az = 1;
const nF = N * N * N;
const nC = N * (N >> 1) * N;

const zeros = (n) => new Float64Array(n);

// Dense P as a matrix [nF][nC].
const Pmat = Array.from({ length: nF }, () => new Float64Array(nC));
for (let j = 0; j < nC; j++) {
  const e = zeros(nC);
  e[j] = 1;
  const col = prolongYZ(e, N, N, N, false);
  for (let k = 0; k < nF; k++) Pmat[k][j] = col[k];
}
// Dense R: Rcol[j] = R e_j is a coarse vector (column j of R).
const Rcol = [];
for (let j = 0; j < nF; j++) {
  const e = zeros(nF);
  e[j] = 1;
  Rcol.push(restrictYZ(e, N, N, N, false));
}
// Dense A.
const A = [];
for (let j = 0; j < nF; j++) {
  const e = zeros(nF);
  e[j] = 1;
  A.push(applyADims(e, N, N, N, zeros(nF), ax, ay, az));
}

// R == 0.5 P^T ?
let dRP = 0;
for (let i = 0; i < nC; i++) for (let j = 0; j < nF; j++) dRP = Math.max(dRP, Math.abs(Rcol[j][i] - 0.5 * Pmat[j][i]));
// A symmetric ?
let dA = 0;
for (let i = 0; i < nF; i++) for (let j = 0; j < nF; j++) dA = Math.max(dA, Math.abs(A[i][j] - A[j][i]));
console.log("max |R - 0.5 P^T| =", dRP.toExponential(2), "| max |A - A^T| =", dA.toExponential(2));

// A_c = R A P.
const AP = A.map((row) => {
  const out = new Float64Array(nC);
  for (let k = 0; k < nF; k++) {
    const a = row[k];
    if (a === 0) continue;
    for (let j = 0; j < nC; j++) out[j] += a * Pmat[k][j];
  }
  return out;
});
const Ac = Array.from({ length: nC }, () => new Float64Array(nC));
for (let k = 0; k < nF; k++) {
  const rcol = Rcol[k];
  for (let i = 0; i < nC; i++) {
    const rv = rcol[i];
    if (rv === 0) continue;
    const APk = AP[k];
    for (let j = 0; j < nC; j++) Ac[i][j] += rv * APk[j];
  }
}
let dAc = 0;
for (let i = 0; i < nC; i++) for (let j = 0; j < nC; j++) dAc = Math.max(dAc, Math.abs(Ac[i][j] - Ac[j][i]));
let mx = 0;
for (const row of Ac) for (const v of row) mx = Math.max(mx, Math.abs(v));
console.log("explicit A_c: max |A_c - A_c^T| =", dAc.toExponential(2), "| max |A_c| =", mx.toExponential(2));

// Stencil comparison per coarse index.
for (const i of [0, 1, 8, 16, 64]) {
  const entries = [];
  for (let j = 0; j < nF; j++) {
    const rv = Rcol[j][i];
    const pv = 0.5 * Pmat[j][i];
    if (Math.abs(rv) > 1e-12 || Math.abs(pv) > 1e-12) {
      entries.push(`${j}(${Math.floor(j / (N * N))},${Math.floor(j / N) % N},${j % N}):R=${rv.toFixed(3)}/P=${pv.toFixed(3)}`);
    }
  }
  console.log("coarse i=" + i + ":", entries.join(" "));
}

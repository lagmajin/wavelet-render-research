// Experiment I -- Wavelet x Multigrid.
//
// Solve the periodic 2D Poisson equation -Laplacian u = f on N x N with the
// 5-point stencil (zero-mean subspace), f = A u* for a known smooth u*.
// Methods compared (iterations to a relative residual of 1e-8):
//
//   jacobi        damped Jacobi, omega = 2/3
//   cg            plain conjugate gradients
//   pcg-haar      CG preconditioned by diagonal scaling in the Haar basis,
//   pcg-d4        weights ~ 2^{2j} per level (the classic wavelet diagonal
//                 preconditioner for elliptic problems, Bramble-Cohen-Xu)
//   mg-bilinear   geometric multigrid V-cycle, bilinear transfers
//   mg-haar       multigrid V-cycle whose restriction/prolongation are the
//                 Haar analysis/synthesis pair (wavelet transfers)
//   mgpcg         CG preconditioned by the bilinear V-cycle
//
// This is the S theme "Wavelet x Multigrid": wavelets appear both as the
// preconditioner and as multigrid transfer operators.

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { solveCyclicTridiagonal } from "../src/linalg.mjs";

const TAU = 2 * Math.PI;

const mean = (a) => {
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
};

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

const norm = (a) => Math.sqrt(dot(a, a));

// Periodic 5-point Laplacian.
function applyA(u, N, out = new Float64Array(N * N)) {
  for (let r = 0; r < N; r++) {
    const rm = ((r - 1 + N) % N) * N;
    const rp = ((r + 1) % N) * N;
    const r0 = r * N;
    for (let c = 0; c < N; c++) {
      const cm = (c - 1 + N) % N;
      const cp = (c + 1) % N;
      out[r0 + c] = 4 * u[r0 + c] - u[r0 + cm] - u[r0 + cp] - u[rm + c] - u[rp + c];
    }
  }
  return out;
}

function exactSolution(N) {
  const u = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const x = (c + 0.5) / N;
      const y = (r + 0.5) / N;
      u[r * N + c] =
        Math.sin(TAU * x) * Math.cos(TAU * y) +
        0.4 * Math.sin(2 * TAU * x + 0.7) * Math.cos(TAU * 1.5 * y) +
        0.25 * Math.cos(TAU * 3 * x) * Math.sin(TAU * 2 * y + 0.3);
    }
  }
  return u;
}

function relResidual(u, f, N) {
  const r = applyA(u, N);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  return norm(r) / norm(f);
}

// ---------------------------------------------------------------- smoothers
function smooth(u, f, N, nu, omega = 2 / 3) {
  const r = new Float64Array(N * N);
  for (let it = 0; it < nu; it++) {
    applyA(u, N, r);
    for (let i = 0; i < u.length; i++) u[i] += (omega / 4) * (f[i] - r[i]);
  }
}

// ------------------------------------------------------------- MG transfers
function restrictBilinear(r, N) {
  const M = N >> 1;
  const rc = new Float64Array(M * M);
  const g = (rr, cc) => r[((rr + N) % N) * N + ((cc + N) % N)];
  for (let R = 0; R < M; R++) {
    for (let C = 0; C < M; C++) {
      const r0 = 2 * R;
      const c0 = 2 * C;
      rc[R * M + C] =
        (4 * g(r0, c0) +
          2 * (g(r0 - 1, c0) + g(r0 + 1, c0) + g(r0, c0 - 1) + g(r0, c0 + 1)) +
          g(r0 - 1, c0 - 1) +
          g(r0 - 1, c0 + 1) +
          g(r0 + 1, c0 - 1) +
          g(r0 + 1, c0 + 1)) /
        16;
    }
  }
  return rc;
}

function prolongBilinear(ec, N) {
  const M = N >> 1;
  const u = new Float64Array(N * N);
  for (let R = 0; R < M; R++) {
    for (let C = 0; C < M; C++) {
      const e = ec[R * M + C];
      const eR = ec[R * M + ((C + 1) % M)];
      const eD = ec[((R + 1) % M) * M + C];
      const eDR = ec[((R + 1) % M) * M + ((C + 1) % M)];
      u[2 * R * N + 2 * C] = e;
      u[2 * R * N + 2 * C + 1] = 0.5 * (e + eR);
      u[(2 * R + 1) * N + 2 * C] = 0.5 * (e + eD);
      u[(2 * R + 1) * N + 2 * C + 1] = 0.25 * (e + eR + eD + eDR);
    }
  }
  return u;
}

function restrictHaar(r, N) {
  const M = N >> 1;
  const rc = new Float64Array(M * M);
  for (let R = 0; R < M; R++) {
    for (let C = 0; C < M; C++) {
      rc[R * M + C] =
        (r[2 * R * N + 2 * C] +
          r[2 * R * N + 2 * C + 1] +
          r[(2 * R + 1) * N + 2 * C] +
          r[(2 * R + 1) * N + 2 * C + 1]) /
        4;
    }
  }
  return rc;
}

function prolongHaar(ec, N) {
  const M = N >> 1;
  const u = new Float64Array(N * N);
  for (let R = 0; R < M; R++) {
    for (let C = 0; C < M; C++) {
      const e = ec[R * M + C];
      u[2 * R * N + 2 * C] = e;
      u[2 * R * N + 2 * C + 1] = e;
      u[(2 * R + 1) * N + 2 * C] = e;
      u[(2 * R + 1) * N + 2 * C + 1] = e;
    }
  }
  return u;
}

// --------------------------------------------------------------- V-cycle
function vcycle(u, f, N, opts) {
  if (N <= 4) {
    smooth(u, f, N, 60);
    return;
  }
  smooth(u, f, N, opts.nu1, opts.omega);
  const r = applyA(u, N);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const haar = opts.transfer === "haar";
  const rc = haar ? restrictHaar(r, N) : restrictBilinear(r, N);
  // For the unscaled 5-point stencil, A_{2h} ~ 4 A_h on smooth modes (since
  // A_h ~ h^2 (-Laplacian)), so the coarse residual must be scaled by 4.
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((N >> 1) * (N >> 1));
  vcycle(ec, rc, N >> 1, opts);
  const e = haar ? prolongHaar(ec, N) : prolongBilinear(ec, N);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smooth(u, f, N, opts.nu2, opts.omega);
}

// --------------------------------------------------------------- solvers
function jacobiSolve(N, f, { tol, maxIter }) {
  const u = new Float64Array(N * N);
  const history = [];
  const r = new Float64Array(N * N);
  const nf = norm(f);
  for (let it = 1; it <= maxIter; it++) {
    applyA(u, N, r);
    for (let i = 0; i < u.length; i++) u[i] += (2 / 3 / 4) * (f[i] - r[i]);
    const rel = relResidual(u, f, N);
    history.push(rel);
    if (rel < tol) return { iterations: it, history, converged: true, u };
    if (!Number.isFinite(rel) || rel > 1e6 * nf) break;
  }
  return { iterations: history.length, history, converged: false, u };
}

function cgSolve(N, f, { tol, maxIter, precond = null }) {
  const u = new Float64Array(N * N);
  const r = Float64Array.from(f);
  const z = precond ? precond(r) : Float64Array.from(r);
  const p = Float64Array.from(z);
  const Ap = new Float64Array(N * N);
  let rz = dot(r, z);
  const nf = norm(f);
  const history = [norm(r) / nf];
  if (history[0] < tol) return { iterations: 0, history, converged: true, u };
  for (let it = 1; it <= maxIter; it++) {
    applyA(p, N, Ap);
    const alpha = rz / dot(p, Ap);
    for (let i = 0; i < u.length; i++) {
      u[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    const rel = norm(r) / nf;
    history.push(rel);
    if (rel < tol) return { iterations: it, history, converged: true, u };
    const zNew = precond ? precond(r) : Float64Array.from(r);
    const rzNew = dot(r, zNew);
    const beta = rzNew / rz;
    rz = rzNew;
    for (let i = 0; i < p.length; i++) p[i] = zNew[i] + beta * p[i];
  }
  return { iterations: maxIter, history, converged: false, u };
}

function mgSolve(N, f, { tol, maxIter, transfer = "bilinear", omega = 2 / 3 }) {
  const u = new Float64Array(N * N);
  const history = [];
  const opts = { transfer, nu1: 2, nu2: 2, omega };
  const nf = norm(f);
  for (let it = 1; it <= maxIter; it++) {
    vcycle(u, f, N, opts);
    const rel = relResidual(u, f, N);
    history.push(rel);
    if (rel < tol) return { iterations: it, history, converged: true, u };
  }
  return { iterations: maxIter, history, converged: false, u };
}

// Wavelet diagonal preconditioner: B = W^T diag(1/w) W, where w is the exact
// diagonal of the Laplacian in the (translation-invariant) wavelet basis.
// The diagonal is computed numerically once per level and orientation by
// applying A to a single basis vector.
function waveletDiagonalConstant(N, levels, bank) {
  const w = new Float64Array(N * N);
  const diagonalOf = (idx) => {
    const coef = new Float64Array(N * N);
    coef[idx] = 1;
    const psi = idwt2(coef, N, levels, bank.h);
    const Apsi = applyA(psi, N);
    let d = 0;
    for (let i = 0; i < psi.length; i++) d += psi[i] * Apsi[i];
    return Math.max(d, 1e-12);
  };

  const K = N >> levels;
  const dApprox = diagonalOf(0);
  for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) w[r * N + c] = dApprox;

  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    const ds = [
      diagonalOf(half * N + 0), // vertical detail
      diagonalOf(0 * N + half), // horizontal detail
      diagonalOf(half * N + half), // diagonal detail
    ];
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < M; c++) {
        if (r < half && c < half) continue;
        const q = r >= half && c < half ? 0 : r < half && c >= half ? 1 : 2;
        w[r * N + c] = ds[q];
      }
    }
  }
  return w;
}

function makeWaveletPrecond(N, levels, bank) {
  const w = waveletDiagonalConstant(N, levels, bank);
  return (r) => {
    const c = dwt2(r, N, levels, bank.h);
    for (let i = 0; i < c.length; i++) c[i] /= w[i];
    return idwt2(c, N, levels, bank.h);
  };
}

export function runExpI({ N = 128, tol = 1e-8, maxIter = 4000 } = {}) {
  const uStar = exactSolution(N);
  const f = applyA(uStar, N);
  const levels = Math.max(1, Math.log2(N) - 2);
  const rows = [];

  const push = (name, res) => {
    const err = (() => {
      const d = Float64Array.from(res.u, (v, i) => v - uStar[i]);
      const md = mean(d);
      let e2 = 0;
      let ref2 = 0;
      for (let i = 0; i < d.length; i++) e2 += (d[i] - md) ** 2;
      for (let i = 0; i < uStar.length; i++) ref2 += uStar[i] * uStar[i];
      return Math.sqrt(e2 / ref2);
    })();
    rows.push({
      method: name,
      iterations: res.iterations,
      converged: res.converged,
      finalResidual: res.history[res.history.length - 1],
      finalError: err,
      history: res.history,
    });
  };

  push("jacobi", jacobiSolve(N, f, { tol, maxIter: Math.min(maxIter, 3000) }));
  push("cg", cgSolve(N, f, { tol, maxIter }));
  push("pcg-haar", cgSolve(N, f, { tol, maxIter, precond: makeWaveletPrecond(N, levels, HAAR) }));
  push("pcg-d4", cgSolve(N, f, { tol, maxIter, precond: makeWaveletPrecond(N, levels, D4) }));
  push("mg-bilinear", mgSolve(N, f, { tol, maxIter: 100, transfer: "bilinear" }));
  push("mg-haar", mgSolve(N, f, { tol, maxIter: 100, transfer: "haar" }));
  push(
    "mgpcg",
    cgSolve(N, f, {
      tol,
      maxIter,
      precond: (r) => {
        const u = new Float64Array(N * N);
        vcycle(u, r, N, { transfer: "bilinear", nu1: 2, nu2: 2 });
        return u;
      },
    }),
  );

  return { N, tol, levels, rows };
}

// ---------------------------------------------------------------------------
// Variable-coefficient extension: -div(a grad u) = f on the torus with face
// coefficients ax (x direction) and ay (y direction). This covers smooth
// variable coefficients, high contrast and anisotropy (ay << ax).
//
// The wavelet diagonal preconditioner uses the exact constant-coefficient
// diagonal scaled by the local average of a over each wavelet support (frozen
// coefficient approximation). Multigrid rediscretizes the operator on
// coarsened faces.

function cellField(N, fn) {
  const a = new Float64Array(N * N);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) a[r * N + c] = fn((c + 0.5) / N, (r + 0.5) / N);
  return a;
}

function faceCoefficients(N, aFn) {
  const a = cellField(N, aFn);
  const ax = new Float64Array(N * N);
  const ay = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      ax[r * N + c] = 0.5 * (a[r * N + c] + a[r * N + ((c + 1) % N)]);
      ay[r * N + c] = 0.5 * (a[r * N + c] + a[((r + 1) % N) * N + c]);
    }
  }
  return { a, ax, ay };
}

function coarsenFaces(ax, ay, N) {
  const M = N >> 1;
  const axc = new Float64Array(M * M);
  const ayc = new Float64Array(M * M);
  for (let I = 0; I < M; I++) {
    for (let J = 0; J < M; J++) {
      axc[I * M + J] = 0.5 * (ax[2 * I * N + 2 * J + 1] + ax[(2 * I + 1) * N + 2 * J + 1]);
      ayc[I * M + J] = 0.5 * (ay[(2 * I + 1) * N + 2 * J] + ay[(2 * I + 1) * N + 2 * J + 1]);
    }
  }
  return { ax: axc, ay: ayc };
}

function applyAVC(u, N, out, ax, ay) {
  for (let r = 0; r < N; r++) {
    const rm = ((r - 1 + N) % N) * N;
    const rp = ((r + 1) % N) * N;
    const r0 = r * N;
    for (let c = 0; c < N; c++) {
      const cm = (c - 1 + N) % N;
      const cp = (c + 1) % N;
      const idx = r0 + c;
      const e = ax[idx];
      const w = ax[r0 + cm];
      const s = ay[idx];
      const n = ay[rm + c];
      out[idx] = (e + w + s + n) * u[idx] - e * u[r0 + cp] - w * u[r0 + cm] - s * u[rp + c] - n * u[rm + c];
    }
  }
  return out;
}

function diagAVC(N, ax, ay) {
  const d = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const idx = r * N + c;
      d[idx] = ax[idx] + ax[r * N + ((c - 1 + N) % N)] + ay[idx] + ay[((r - 1 + N) % N) * N + c];
    }
  }
  return d;
}

function buildLevels(N, aFn, ayScale) {
  const base = faceCoefficients(N, aFn);
  let ax = base.ax;
  let ay = Float64Array.from(base.ay, (v) => v * ayScale);
  const data = [];
  let n = N;
  for (;;) {
    data.push({ N: n, ax, ay, diag: diagAVC(n, ax, ay) });
    if (n <= 4) break;
    ({ ax, ay } = coarsenFaces(ax, ay, n));
    n >>= 1;
  }
  return { data, a: base.a };
}

function smoothVC(u, f, level, data, nu, omega = 2 / 3) {
  const { N: Nl, ax, ay, diag } = data[level];
  const r = new Float64Array(Nl * Nl);
  for (let it = 0; it < nu; it++) {
    applyAVC(u, Nl, r, ax, ay);
    for (let i = 0; i < u.length; i++) u[i] += omega * ((f[i] - r[i]) / diag[i]);
  }
}

// x-line Gauss-Seidel: each row is solved exactly in x with the current
// y-neighbour values on the right-hand side. This is the standard remedy for
// anisotropy with strong coupling in x.
function lineSmoothX(u, f, level, data, nu) {
  const { N: Nl, ax, ay } = data[level];
  const lower = new Float64Array(Nl);
  const diagRow = new Float64Array(Nl);
  const upper = new Float64Array(Nl);
  const rhs = new Float64Array(Nl);
  for (let it = 0; it < nu; it++) {
    for (let r = 0; r < Nl; r++) {
      const rm = ((r - 1 + Nl) % Nl) * Nl;
      const rp = ((r + 1) % Nl) * Nl;
      const r0 = r * Nl;
      for (let c = 0; c < Nl; c++) {
        const idx = r0 + c;
        const e = ax[idx];
        const w = ax[r0 + ((c - 1 + Nl) % Nl)];
        const s = ay[idx];
        const nn = ay[rm + c];
        lower[c] = -w;
        diagRow[c] = e + w + s + nn;
        upper[c] = -e;
        rhs[c] = f[idx] + s * u[rp + c] + nn * u[rm + c];
      }
      const x = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
      for (let c = 0; c < Nl; c++) u[r0 + c] = x[c];
    }
  }
}

function smoothLevel(u, f, level, data, nu, smoother) {
  if (smoother === "line-x") lineSmoothX(u, f, level, data, nu);
  else smoothVC(u, f, level, data, nu);
}

function vcycleVC(u, f, level, data, opts) {
  const Nl = data[level].N;
  if (Nl <= 4) {
    smoothVC(u, f, level, data, 60);
    return;
  }
  smoothLevel(u, f, level, data, opts.nu1, opts.smoother);
  const r = new Float64Array(Nl * Nl);
  applyAVC(u, Nl, r, data[level].ax, data[level].ay);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const rc = opts.transfer === "haar" ? restrictHaar(r, Nl) : restrictBilinear(r, Nl);
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((Nl >> 1) * (Nl >> 1));
  vcycleVC(ec, rc, level + 1, data, opts);
  const e = opts.transfer === "haar" ? prolongHaar(ec, Nl) : prolongBilinear(ec, Nl);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smoothLevel(u, f, level, data, opts.nu2, opts.smoother);
}

function relResVC(u, f, d0) {
  const r = new Float64Array(d0.N * d0.N);
  applyAVC(u, d0.N, r, d0.ax, d0.ay);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  return norm(r) / norm(f);
}

function makeWaveletPrecondVC(N, levels, bank, aImg) {
  const w0 = waveletDiagonalConstant(N, levels, bank);
  const w = new Float64Array(N * N);
  const aAvgBlock = (oy, ox, s) => {
    let sum = 0;
    for (let r = 0; r < s; r++) {
      for (let c = 0; c < s; c++) sum += aImg[((oy + r) % N) * N + ((ox + c) % N)];
    }
    return sum / (s * s);
  };
  const K = N >> levels;
  const sA = 1 << levels;
  for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) w[r * N + c] = w0[r * N + c] * aAvgBlock(r * sA, c * sA, sA);
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    const s = 2 ** (lev + 1);
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < M; c++) {
        if (r < half && c < half) continue;
        const oy = (r % half) * s;
        const ox = (c % half) * s;
        w[r * N + c] = w0[r * N + c] * aAvgBlock(oy, ox, s);
      }
    }
  }
  return (r) => {
    const c = dwt2(r, N, levels, bank.h);
    for (let i = 0; i < c.length; i++) c[i] /= w[i];
    return idwt2(c, N, levels, bank.h);
  };
}

function cgVC(N, f, data, { tol, maxIter, precond = null }) {
  const u = new Float64Array(N * N);
  const r = Float64Array.from(f);
  const z = precond ? precond(r) : Float64Array.from(r);
  const p = Float64Array.from(z);
  const Ap = new Float64Array(N * N);
  const { ax, ay } = data[0];
  let rz = dot(r, z);
  const nf = norm(f);
  const history = [norm(r) / nf];
  if (history[0] < tol) return { iterations: 0, history, converged: true, u };
  for (let it = 1; it <= maxIter; it++) {
    applyAVC(p, N, Ap, ax, ay);
    const alpha = rz / dot(p, Ap);
    for (let i = 0; i < u.length; i++) {
      u[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    const rel = norm(r) / nf;
    history.push(rel);
    if (rel < tol) return { iterations: it, history, converged: true, u };
    const zNew = precond ? precond(r) : Float64Array.from(r);
    const rzNew = dot(r, zNew);
    const beta = rzNew / rz;
    rz = rzNew;
    for (let i = 0; i < p.length; i++) p[i] = zNew[i] + beta * p[i];
  }
  return { iterations: maxIter, history, converged: false, u };
}

function jacobiVC(N, f, data, { tol, maxIter }) {
  const u = new Float64Array(N * N);
  const r = new Float64Array(N * N);
  const history = [];
  const { ax, ay, diag } = data[0];
  for (let it = 1; it <= maxIter; it++) {
    applyAVC(u, N, r, ax, ay);
    for (let i = 0; i < u.length; i++) u[i] += (2 / 3) * ((f[i] - r[i]) / diag[i]);
    history.push(relResVC(u, f, data[0]));
    if (history[history.length - 1] < tol) return { iterations: it, history, converged: true, u };
  }
  return { iterations: maxIter, history, converged: false, u };
}

function mgVC(N, f, data, { tol, maxIter, transfer = "bilinear", smoother = "jacobi" }) {
  const u = new Float64Array(N * N);
  const history = [];
  const opts = { transfer, nu1: 2, nu2: 2, smoother };
  for (let it = 1; it <= maxIter; it++) {
    vcycleVC(u, f, 0, data, opts);
    history.push(relResVC(u, f, data[0]));
    if (history[history.length - 1] < tol) return { iterations: it, history, converged: true, u };
  }
  return { iterations: maxIter, history, converged: false, u };
}

// Cross-repo check: provable-skips reports an LFA-optimal two-grid smoother
// weight of sigma = 0.8 (vs 2/3 for smoothing alone). Sweep omega in our
// wavelet-transfer V-cycle.
export function runExpIOmega({ N = 128, tol = 1e-8, omegas = [0.5, 2 / 3, 0.8, 0.9, 1.0] } = {}) {
  const uStar = exactSolution(N);
  const f = applyA(uStar, N);
  const rows = [];
  for (const transfer of ["bilinear", "haar"]) {
    for (const omega of omegas) {
      const res = mgSolve(N, f, { tol, maxIter: 100, transfer, omega });
      rows.push({
        transfer,
        omega,
        iterations: res.iterations,
        converged: res.converged,
        finalResidual: res.history[res.history.length - 1],
      });
    }
  }
  return { N, tol, rows };
}

export function runExpIVC({ N = 64, tol = 1e-8, maxIter = 3000 } = {}) {
  const cases = [
    { name: "smooth a", aFn: (x, y) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y), ayScale: 1 },
    { name: "high contrast 1000:1", aFn: (x, y) => ((Math.floor(x * 4) + Math.floor(y * 4)) & 1 ? 1000 : 1), ayScale: 1 },
    { name: "anisotropic 1:1e-3", aFn: () => 1, ayScale: 1e-3 },
  ];
  const rows = [];
  const uStar = exactSolution(N);
  const levels = Math.max(1, Math.log2(N) - 2);
  for (const kase of cases) {
    const { data, a } = buildLevels(N, kase.aFn, kase.ayScale);
    const f = new Float64Array(N * N);
    applyAVC(uStar, N, f, data[0].ax, data[0].ay);
    const methods = [
      ["jacobi", jacobiVC(N, f, data, { tol, maxIter: 2000 })],
      ["cg", cgVC(N, f, data, { tol, maxIter })],
      ["pcg-haar", cgVC(N, f, data, { tol, maxIter, precond: makeWaveletPrecondVC(N, levels, HAAR, a) })],
      ["pcg-d4", cgVC(N, f, data, { tol, maxIter, precond: makeWaveletPrecondVC(N, levels, D4, a) })],
      ["mg-bilinear", mgVC(N, f, data, { tol, maxIter: 100, transfer: "bilinear" })],
      ["mg-haar", mgVC(N, f, data, { tol, maxIter: 100, transfer: "haar" })],
      ["mg-line-bilinear", mgVC(N, f, data, { tol, maxIter: 100, transfer: "bilinear", smoother: "line-x" })],
      ["mg-line-haar", mgVC(N, f, data, { tol, maxIter: 100, transfer: "haar", smoother: "line-x" })],
      [
        "mgpcg",
        cgVC(N, f, data, {
          tol,
          maxIter,
          precond: (r) => {
            const u = new Float64Array(N * N);
            vcycleVC(u, r, 0, data, { nu1: 2, nu2: 2, transfer: "bilinear" });
            return u;
          },
        }),
      ],
    ];
    for (const [name, res] of methods) {
      const d = Float64Array.from(res.u, (v, i) => v - uStar[i]);
      const md = mean(d);
      let e2 = 0;
      let ref2 = 0;
      for (let i = 0; i < d.length; i++) e2 += (d[i] - md) ** 2;
      for (let i = 0; i < uStar.length; i++) ref2 += uStar[i] * uStar[i];
      rows.push({
        case: kase.name,
        method: name,
        iterations: res.iterations,
        converged: res.converged,
        finalResidual: res.history[res.history.length - 1],
        finalError: Math.sqrt(e2 / ref2),
        history: res.history,
      });
    }
  }
  return { N, tol, rows };
}

// Contrast sweep: how the Haar-transfer V-cycle compares with the bilinear
// one as the checkerboard coefficient contrast grows.
export function runExpIContrast({ N = 64, contrasts = [1, 10, 100, 1000], tol = 1e-8, maxIter = 100 } = {}) {
  const uStar = exactSolution(N);
  const rows = [];
  for (const C of contrasts) {
    const aFn = (x, y) => ((Math.floor(x * 4) + Math.floor(y * 4)) & 1 ? C : 1);
    const { data } = buildLevels(N, aFn, 1);
    const f = new Float64Array(N * N);
    applyAVC(uStar, N, f, data[0].ax, data[0].ay);
    for (const transfer of ["bilinear", "haar"]) {
      const res = mgVC(N, f, data, { tol, maxIter, transfer });
      rows.push({
        contrast: C,
        transfer,
        iterations: res.iterations,
        converged: res.converged,
        finalResidual: res.history[res.history.length - 1],
      });
    }
  }
  return { N, contrasts, rows };
}

// Genuine wavelet-coarse-space multigrid (WMG). The hierarchy is the Haar
// multiresolution one: at level j the coarse space is V_j (the top-left
// (N>>j)^2 coefficient block) and the complement is the detail space.
// - the operator in coefficient space is A_hat = W A W^T
// - the coarse operator is the Galerkin block A_j = W_c A W_c^T, applied by
//   embedding into the full array, applying A_hat and projecting back
// - smoothing acts only on the detail-space coefficients of that level
export function runExpIWMG({ N = 64, tol = 1e-8, maxIter = 100, nu = 1, omega = 2 / 3, full = false, omegaC = 1 } = {}) {
  const uStar = exactSolution(N);
  const f = applyA(uStar, N);
  const levels = Math.max(1, Math.log2(N) - 2);
  const Ahat = (v) => dwt2(applyA(idwt2(v, N, levels, HAAR.h), N), N, levels, HAAR.h);
  const fHat = dwt2(f, N, levels, HAAR.h);

  const applyLevel = (level, v) => {
    const M = N >> level;
    const full = new Float64Array(N * N);
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) full[r * N + c] = v[r * M + c];
    const res = Ahat(full);
    const out = new Float64Array(M * M);
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) out[r * M + c] = res[r * N + c];
    return out;
  };

  // Exact diagonal by probes: for constant coefficients every level operator
  // is translation invariant, so one probe per (global level, orientation)
  // determines the whole diagonal class.
  const diags = [];
  const probe = (level, idx) => {
    const M = N >> level;
    const e = new Float64Array(M * M);
    e[idx] = 1;
    return applyLevel(level, e)[idx];
  };
  for (let level = 0; ; level++) {
    const M = N >> level;
    const dg = new Float64Array(M * M);
    for (let L = level; L < levels; L++) {
      const ML = N >> L;
      const half = ML >> 1;
      const ds = [probe(level, half * M), probe(level, half), probe(level, half * M + half)];
      for (let r = 0; r < ML; r++) {
        for (let c = 0; c < ML; c++) {
          if (r < half && c < half) continue;
          const q = r >= half && c < half ? 0 : r < half && c >= half ? 1 : 2;
          dg[r * M + c] = ds[q];
        }
      }
    }
    const K = N >> levels;
    const dApprox = probe(level, 0);
    for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) dg[r * M + c] = dApprox;
    diags.push(dg);
    if (M <= 4) break;
  }

  const vc = (u, rhs, level) => {
    const M = N >> level;
    const n = M * M;
    const dg = diags[level];
    const half = M >> 1;
    const smoothDetails = (times) => {
      for (let q = 0; q < times; q++) {
        const Au = applyLevel(level, u);
        for (let r = 0; r < M; r++) {
          for (let c = 0; c < M; c++) {
            if (!full && r < half && c < half) continue;
            const i = r * M + c;
            u[i] += omega * ((rhs[i] - Au[i]) / dg[i]);
          }
        }
      }
    };
    if (M <= 4) {
      for (let q = 0; q < 60; q++) {
        const Au = applyLevel(level, u);
        for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au[i]) / dg[i]);
      }
      return;
    }
    smoothDetails(nu);
    const Au = applyLevel(level, u);
    const rc = new Float64Array(half * half);
    for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) rc[r * half + c] = rhs[r * M + c] - Au[r * M + c];
    const ec = new Float64Array(half * half);
    vc(ec, rc, level + 1);
    for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) u[r * M + c] += omegaC * ec[r * half + c];
    smoothDetails(nu);
  };

  const u = new Float64Array(N * N);
  const history = [];
  for (let it = 1; it <= maxIter; it++) {
    vc(u, fHat, 0);
    const au = Ahat(u);
    let rn = 0;
    let fn = 0;
    for (let i = 0; i < u.length; i++) {
      rn += (fHat[i] - au[i]) ** 2;
      fn += fHat[i] * fHat[i];
    }
    const rel = Math.sqrt(rn / fn);
    history.push(rel);
    if (rel < tol) return { N, nu, iterations: it, converged: true, finalResidual: rel, history };
  }
  return { N, nu, iterations: maxIter, converged: false, finalResidual: history[history.length - 1], history };
}

// WMG preconditioner for the 2D constant-coefficient Poisson problem, with the
// exact Galerkin diagonal at every level (SPD V-cycle), used inside CG.
export function runExpIWMGPCG({ N = 32, tol = 1e-8, maxIter = 100, nu = 2, omega = 2 / 3 } = {}) {
  const uStar = exactSolution(N);
  const f = applyA(uStar, N);
  const levels = Math.max(1, Math.log2(N) - 2);
  const Ahat = (v) => dwt2(applyA(idwt2(v, N, levels, HAAR.h), N), N, levels, HAAR.h);
  const fHat = dwt2(f, N, levels, HAAR.h);
  const applyLevel = (level, v) => {
    const M = N >> level;
    const full = new Float64Array(N * N);
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) full[r * N + c] = v[r * M + c];
    const res = Ahat(full);
    const out = new Float64Array(M * M);
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) out[r * M + c] = res[r * N + c];
    return out;
  };
  // Exact diagonal by probes: for constant coefficients every level operator
  // is translation invariant, so one probe per (global level, orientation)
  // determines the whole diagonal class.
  const diags = [];
  const probe = (level, idx) => {
    const M = N >> level;
    const e = new Float64Array(M * M);
    e[idx] = 1;
    return applyLevel(level, e)[idx];
  };
  for (let level = 0; ; level++) {
    const M = N >> level;
    const dg = new Float64Array(M * M);
    for (let L = level; L < levels; L++) {
      const ML = N >> L;
      const half = ML >> 1;
      const ds = [probe(level, half * M), probe(level, half), probe(level, half * M + half)];
      for (let r = 0; r < ML; r++) {
        for (let c = 0; c < ML; c++) {
          if (r < half && c < half) continue;
          const q = r >= half && c < half ? 0 : r < half && c >= half ? 1 : 2;
          dg[r * M + c] = ds[q];
        }
      }
    }
    const K = N >> levels;
    const dApprox = probe(level, 0);
    for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) dg[r * M + c] = dApprox;
    diags.push(dg);
    if (M <= 4) break;
  }
  const vc = (u, rhs, level) => {
    const M = N >> level;
    const n = M * M;
    const dg = diags[level];
    if (M <= 4) {
      for (let q = 0; q < 60; q++) {
        const Au = applyLevel(level, u);
        for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au[i]) / dg[i]);
      }
      return;
    }
    for (let q = 0; q < nu; q++) {
      const Au = applyLevel(level, u);
      for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au[i]) / dg[i]);
    }
    const Au = applyLevel(level, u);
    const half = M >> 1;
    const rc = new Float64Array(half * half);
    for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) rc[r * half + c] = rhs[r * M + c] - Au[r * M + c];
    const ec = new Float64Array(half * half);
    vc(ec, rc, level + 1);
    for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) u[r * M + c] += ec[r * half + c];
    for (let q = 0; q < nu; q++) {
      const Au2 = applyLevel(level, u);
      for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au2[i]) / dg[i]);
    }
  };
  const precond = (r) => {
    const u = new Float64Array(N * N);
    vc(u, r, 0);
    return u;
  };
  const solve = (usePrecond) => {
    const n = N * N;
    const x = new Float64Array(n);
    const r = Float64Array.from(fHat);
    const z = usePrecond ? precond(r) : Float64Array.from(r);
    const p = Float64Array.from(z);
    const Ap = new Float64Array(n);
    let rz = dot(r, z);
    const nf = norm(fHat);
    for (let it = 1; it <= maxIter; it++) {
      Ap.set(Ahat(p));
      const alpha = rz / dot(p, Ap);
      for (let i = 0; i < n; i++) {
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
      }
      const rel = norm(r) / nf;
      if (rel < tol) return { iterations: it, converged: true, finalResidual: rel };
      const zNew = usePrecond ? precond(r) : Float64Array.from(r);
      const rzNew = dot(r, zNew);
      const beta = rzNew / rz;
      rz = rzNew;
      for (let i = 0; i < n; i++) p[i] = zNew[i] + beta * p[i];
    }
    return { iterations: maxIter, converged: false, finalResidual: norm(r) / nf };
  };
  // Warm-up so the timings are not dominated by JIT.
  {
    const u = new Float64Array(N * N);
    vc(u, Float64Array.from(fHat), 0);
    Ahat(fHat);
  }
  const t0 = performance.now();
  const cg = solve(false);
  const cgMs = performance.now() - t0;
  const t1 = performance.now();
  const pcg = solve(true);
  const pcgMs = performance.now() - t1;
  return { N, rows: [{ method: "cg", ...cg, ms: cgMs }, { method: "wmg-pcg", ...pcg, ms: pcgMs }] };
}

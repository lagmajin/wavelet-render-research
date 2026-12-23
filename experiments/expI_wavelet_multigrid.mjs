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
  smooth(u, f, N, opts.nu1);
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
  smooth(u, f, N, opts.nu2);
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

function mgSolve(N, f, { tol, maxIter, transfer = "bilinear" }) {
  const u = new Float64Array(N * N);
  const history = [];
  const opts = { transfer, nu1: 2, nu2: 2 };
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
function makeWaveletPrecond(N, levels, bank) {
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
      return norm(d) / norm(uStar);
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

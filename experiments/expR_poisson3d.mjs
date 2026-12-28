// Experiment R -- Wavelet x Multigrid in 3D.
//
// Same comparison as experiment I, on the periodic 3D Poisson equation with
// the 7-point stencil at N=32 (32768 unknowns):
//   jacobi, cg, pcg-haar, pcg-d4 (exact wavelet-basis diagonal),
//   mg-bilinear (trilinear transfers), mg-haar (wavelet transfers), mgpcg.
//
// The wavelet diagonal is computed numerically per level and orientation
// (7 detail octants per level + approximation cube). Multigrid rediscretizes
// on the coarse grid and scales the coarse residual by 4 (A_2h ~ 4 A_h for
// the unscaled stencil).

import { HAAR, D4 } from "../src/wavelets.mjs";
import { solveCyclicTridiagonal, eigenSym } from "../src/linalg.mjs";
import { mwtND, imwtND } from "../src/wavelets_nd.mjs";

const TAU = 2 * Math.PI;

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
const norm = (a) => Math.sqrt(dot(a, a));

function applyA3(u, N, out = new Float64Array(N * N * N)) {
  const N2 = N * N;
  for (let k = 0; k < N; k++) {
    const km = ((k - 1 + N) % N) * N2;
    const kp = ((k + 1) % N) * N2;
    const k0 = k * N2;
    for (let r = 0; r < N; r++) {
      const rm = ((r - 1 + N) % N) * N;
      const rp = ((r + 1) % N) * N;
      const r0 = r * N;
      for (let c = 0; c < N; c++) {
        const cm = (c - 1 + N) % N;
        const cp = (c + 1) % N;
        const idx = k0 + r0 + c;
        out[idx] =
          6 * u[idx] -
          u[km + r0 + c] -
          u[kp + r0 + c] -
          u[k0 + rm + c] -
          u[k0 + rp + c] -
          u[k0 + r0 + cm] -
          u[k0 + r0 + cp];
      }
    }
  }
  return out;
}

function exactSolution3(N) {
  const u = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const x = (c + 0.5) / N;
        const y = (r + 0.5) / N;
        const z = (k + 0.5) / N;
        u[(k * N + r) * N + c] =
          Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z) +
          0.4 * Math.cos(2 * TAU * x + 0.5) * Math.sin(TAU * z) * Math.cos(TAU * y) +
          0.25 * Math.sin(TAU * 2 * y + 0.3) * Math.cos(TAU * 3 * z);
      }
    }
  }
  return u;
}

function relResidual3(u, f, N) {
  const r = applyA3(u, N);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  return norm(r) / norm(f);
}

function jacobi3(N, f, { tol, maxIter }) {
  const u = new Float64Array(N * N * N);
  const r = new Float64Array(N * N * N);
  const history = [];
  for (let it = 1; it <= maxIter; it++) {
    applyA3(u, N, r);
    for (let i = 0; i < u.length; i++) u[i] += (2 / 3) * ((f[i] - r[i]) / 6);
    history.push(relResidual3(u, f, N));
    if (history[history.length - 1] < tol) return { iterations: it, history, converged: true, u };
  }
  return { iterations: maxIter, history, converged: false, u };
}

function cg3(N, f, apply, precond, { tol, maxIter }) {
  const n = N * N * N;
  const u = new Float64Array(n);
  const r = Float64Array.from(f);
  const z = precond ? precond(r) : Float64Array.from(r);
  const p = Float64Array.from(z);
  const Ap = new Float64Array(n);
  let rz = dot(r, z);
  const nf = norm(f);
  const history = [norm(r) / nf];
  if (history[0] < tol) return { iterations: 0, history, converged: true, u };
  for (let it = 1; it <= maxIter; it++) {
    apply(p, Ap);
    const alpha = rz / dot(p, Ap);
    for (let i = 0; i < n; i++) {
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

// ------------------------------------------------------------- MG transfers
function restrict3(r, N) {
  const M = N >> 1;
  const rc = new Float64Array(M * M * M);
  const g = (k, rr, cc) => r[(((k + N) % N) * N + ((rr + N) % N)) * N + ((cc + N) % N)];
  const wt = [1, 2, 1];
  for (let K = 0; K < M; K++) {
    for (let R = 0; R < M; R++) {
      for (let C = 0; C < M; C++) {
        let s = 0;
        for (let dk = 0; dk < 3; dk++) {
          for (let dr = 0; dr < 3; dr++) {
            for (let dc = 0; dc < 3; dc++) {
              s += wt[dk] * wt[dr] * wt[dc] * g(2 * K - 1 + dk, 2 * R - 1 + dr, 2 * C - 1 + dc);
            }
          }
        }
        rc[(K * M + R) * M + C] = s / 64;
      }
    }
  }
  return rc;
}

function prolong3(ec, N) {
  const M = N >> 1;
  const u = new Float64Array(N * N * N);
  const g = (k, rr, cc) => ec[(((k % M) + M) % M * M + (((rr % M) + M) % M)) * M + (((cc % M) + M) % M)];
  for (let k = 0; k < N; k++) {
    const kf = k / 2;
    const k0 = Math.floor(kf);
    const tk = kf - k0;
    for (let r = 0; r < N; r++) {
      const rf = r / 2;
      const r0 = Math.floor(rf);
      const tr = rf - r0;
      for (let c = 0; c < N; c++) {
        const cf = c / 2;
        const c0 = Math.floor(cf);
        const tc = cf - c0;
        let s = 0;
        for (let dk = 0; dk < 2; dk++) {
          const wk = dk ? tk : 1 - tk;
          for (let dr = 0; dr < 2; dr++) {
            const wr = dr ? tr : 1 - tr;
            for (let dc = 0; dc < 2; dc++) {
              const wc = dc ? tc : 1 - tc;
              s += wk * wr * wc * g(k0 + dk, r0 + dr, c0 + dc);
            }
          }
        }
        u[(k * N + r) * N + c] = s;
      }
    }
  }
  return u;
}

function restrictHaar3(r, N) {
  const M = N >> 1;
  const rc = new Float64Array(M * M * M);
  for (let K = 0; K < M; K++) {
    for (let R = 0; R < M; R++) {
      for (let C = 0; C < M; C++) {
        let s = 0;
        for (let dk = 0; dk < 2; dk++) {
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              s += r[((2 * K + dk) * N + 2 * R + dr) * N + 2 * C + dc];
            }
          }
        }
        rc[(K * M + R) * M + C] = s / 8;
      }
    }
  }
  return rc;
}

function prolongHaar3(ec, N) {
  const M = N >> 1;
  const u = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        u[(k * N + r) * N + c] = ec[((k >> 1) * M + (r >> 1)) * M + (c >> 1)];
      }
    }
  }
  return u;
}

// --------------------------------------------------------------- V-cycle 3D
function smooth3(u, f, N, nu, omega = 2 / 3) {
  const r = new Float64Array(N * N * N);
  for (let it = 0; it < nu; it++) {
    applyA3(u, N, r);
    for (let i = 0; i < u.length; i++) u[i] += (omega / 6) * (f[i] - r[i]);
  }
}

function vcycle3(u, f, N, opts) {
  if (N <= 4) {
    smooth3(u, f, N, 60);
    return;
  }
  smooth3(u, f, N, opts.nu1);
  const r = applyA3(u, N);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const haar = opts.transfer === "haar";
  const rc = haar ? restrictHaar3(r, N) : restrict3(r, N);
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((N >> 1) ** 3);
  vcycle3(ec, rc, N >> 1, opts);
  const e = haar ? prolongHaar3(ec, N) : prolong3(ec, N);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smooth3(u, f, N, opts.nu2);
}

function mgSolve3(N, f, { tol, maxIter, transfer = "bilinear" }) {
  const u = new Float64Array(N * N * N);
  const history = [];
  const opts = { transfer, nu1: 2, nu2: 2 };
  for (let it = 1; it <= maxIter; it++) {
    vcycle3(u, f, N, opts);
    history.push(relResidual3(u, f, N));
    if (history[history.length - 1] < tol) return { iterations: it, history, converged: true, u };
  }
  return { iterations: maxIter, history, converged: false, u };
}

// Wavelet diagonal preconditioner from exact numerical diagonal entries.
function makeWaveletPrecond3(N, levels, bank) {
  const w = new Float64Array(N * N * N);
  const diagonalOf = (idx) => {
    const coef = new Float64Array(N * N * N);
    coef[idx] = 1;
    const psi = imwtND(coef, [N, N, N], bank.h);
    const Apsi = applyA3(psi, N);
    let d = 0;
    for (let i = 0; i < psi.length; i++) d += psi[i] * Apsi[i];
    return Math.max(d, 1e-12);
  };
  const K = N >> levels;
  const dApprox = diagonalOf(0);
  for (let k = 0; k < K; k++) for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) w[(k * N + r) * N + c] = dApprox;
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    const octant = [];
    for (let dk = 0; dk < 2; dk++) {
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          if (!dk && !dr && !dc) continue;
          octant.push({ dk, dr, dc, d: diagonalOf(((dk ? half : 0) * N + (dr ? half : 0)) * N + (dc ? half : 0)) });
        }
      }
    }
    for (let k = 0; k < M; k++) {
      for (let r = 0; r < M; r++) {
        for (let c = 0; c < M; c++) {
          if (k < half && r < half && c < half) continue;
          const dk = k >= half ? 1 : 0;
          const dr = r >= half ? 1 : 0;
          const dc = c >= half ? 1 : 0;
          const found = octant.find((o) => o.dk === dk && o.dr === dr && o.dc === dc);
          w[(k * N + r) * N + c] = found.d;
        }
      }
    }
  }
  return (r) => {
    const c = mwtND(r, [N, N, N], bank.h);
    for (let i = 0; i < c.length; i++) c[i] /= w[i];
    return imwtND(c, [N, N, N], bank.h);
  };
}

export function runExpR({ N = 32, tol = 1e-8, maxIter = 1500 } = {}) {
  const uStar = exactSolution3(N);
  const f = applyA3(uStar, N);
  const levels = Math.max(1, Math.log2(N) - 2);
  const rows = [];
  const push = (name, res) => {
    const d = Float64Array.from(res.u, (v, i) => v - uStar[i]);
    const md = d.reduce((a, b) => a + b, 0) / d.length;
    let e2 = 0;
    let ref2 = 0;
    for (let i = 0; i < d.length; i++) e2 += (d[i] - md) ** 2;
    for (let i = 0; i < uStar.length; i++) ref2 += uStar[i] * uStar[i];
    rows.push({
      method: name,
      iterations: res.iterations,
      converged: res.converged,
      finalResidual: res.history[res.history.length - 1],
      finalError: Math.sqrt(e2 / ref2),
      history: res.history,
    });
  };

  push("jacobi", jacobi3(N, f, { tol, maxIter: Math.min(maxIter, 500) }));
  push("cg", cg3(N, f, (p, Ap) => applyA3(p, N, Ap), null, { tol, maxIter }));
  push("pcg-haar", cg3(N, f, (p, Ap) => applyA3(p, N, Ap), makeWaveletPrecond3(N, levels, HAAR), { tol, maxIter }));
  push("pcg-d4", cg3(N, f, (p, Ap) => applyA3(p, N, Ap), makeWaveletPrecond3(N, levels, D4), { tol, maxIter }));
  push("mg-bilinear", mgSolve3(N, f, { tol, maxIter: 100, transfer: "bilinear" }));
  push("mg-haar", mgSolve3(N, f, { tol, maxIter: 100, transfer: "haar" }));
  push(
    "mgpcg",
    cg3(N, f, (p, Ap) => applyA3(p, N, Ap), (r) => {
      const u = new Float64Array(N * N * N);
      vcycle3(u, r, N, { transfer: "bilinear", nu1: 2, nu2: 2 });
      return u;
    }, { tol, maxIter }),
  );

  return { N, tol, levels, rows };
}

// ---------------------------------------------------------------------------
// Anisotropic 3D extension: -div(A grad u) with diagonal A = (ax, ay, az) and
// an x-line smoother (exact cyclic tridiagonal solve along x per row) versus
// the point Jacobi smoother, both inside the same trilinear V-cycle.

function applyA3A(u, N, out, ax, ay, az) {
  const N2 = N * N;
  for (let k = 0; k < N; k++) {
    const km = ((k - 1 + N) % N) * N2;
    const kp = ((k + 1) % N) * N2;
    const k0 = k * N2;
    for (let r = 0; r < N; r++) {
      const rm = ((r - 1 + N) % N) * N;
      const rp = ((r + 1) % N) * N;
      const r0 = r * N;
      for (let c = 0; c < N; c++) {
        const cm = (c - 1 + N) % N;
        const cp = (c + 1) % N;
        const idx = k0 + r0 + c;
        out[idx] =
          (2 * ax + 2 * ay + 2 * az) * u[idx] -
          ax * u[k0 + r0 + cm] -
          ax * u[k0 + r0 + cp] -
          ay * u[k0 + rm + c] -
          ay * u[k0 + rp + c] -
          az * u[km + r0 + c] -
          az * u[kp + r0 + c];
      }
    }
  }
  return out;
}

function smoothPoint3A(u, f, N, nu, ax, ay, az, omega = 2 / 3) {
  const r = new Float64Array(N * N * N);
  const diag = 2 * ax + 2 * ay + 2 * az;
  for (let it = 0; it < nu; it++) {
    applyA3A(u, N, r, ax, ay, az);
    for (let i = 0; i < u.length; i++) u[i] += omega * ((f[i] - r[i]) / diag);
  }
}

function smoothLine3(u, f, N, nu, ax, ay, az, dir) {
  const N2 = N * N;
  const diag = 2 * ax + 2 * ay + 2 * az;
  const lower = new Float64Array(N);
  const diagRow = new Float64Array(N);
  const upper = new Float64Array(N);
  const rhs = new Float64Array(N);
  const get = (k, r, c) => u[(k * N + r) * N + c];
  for (let it = 0; it < nu; it++) {
    if (dir === "x") {
      for (let k = 0; k < N; k++) {
        for (let r = 0; r < N; r++) {
          const base = k * N2 + r * N;
          for (let c = 0; c < N; c++) {
            lower[c] = -ax;
            diagRow[c] = diag;
            upper[c] = -ax;
            rhs[c] =
              f[base + c] +
              ay * (get(k, (r - 1 + N) % N, c) + get(k, (r + 1) % N, c)) +
              az * (get((k - 1 + N) % N, r, c) + get((k + 1) % N, r, c));
          }
          const x = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
          for (let c = 0; c < N; c++) u[base + c] = x[c];
        }
      }
    } else if (dir === "y") {
      for (let k = 0; k < N; k++) {
        for (let c = 0; c < N; c++) {
          for (let r = 0; r < N; r++) {
            lower[r] = -ay;
            diagRow[r] = diag;
            upper[r] = -ay;
            rhs[r] =
              f[(k * N + r) * N + c] +
              ax * (get(k, r, (c - 1 + N) % N) + get(k, r, (c + 1) % N)) +
              az * (get((k - 1 + N) % N, r, c) + get((k + 1) % N, r, c));
          }
          const y = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
          for (let r = 0; r < N; r++) u[(k * N + r) * N + c] = y[r];
        }
      }
    } else {
      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          for (let k = 0; k < N; k++) {
            lower[k] = -az;
            diagRow[k] = diag;
            upper[k] = -az;
            rhs[k] =
              f[(k * N + r) * N + c] +
              ax * (get(k, r, (c - 1 + N) % N) + get(k, r, (c + 1) % N)) +
              ay * (get(k, (r - 1 + N) % N, c) + get(k, (r + 1) % N, c));
          }
          const z = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
          for (let k = 0; k < N; k++) u[(k * N + r) * N + c] = z[k];
        }
      }
    }
  }
}

// Alternate x/y/z line sweeps.
function smoothAlternate3(u, f, N, nu, ax, ay, az) {
  for (let it = 0; it < nu; it++) {
    smoothLine3(u, f, N, 1, ax, ay, az, "x");
    smoothLine3(u, f, N, 1, ax, ay, az, "y");
    smoothLine3(u, f, N, 1, ax, ay, az, "z");
  }
}

// Direction-adaptive: sweep every direction whose coefficient is within one
// decade of the largest.
function smoothAdaptive3(u, f, N, nu, ax, ay, az) {
  const maxA = Math.max(ax, ay, az);
  const dirs = [];
  if (ax >= 0.1 * maxA) dirs.push("x");
  if (ay >= 0.1 * maxA) dirs.push("y");
  if (az >= 0.1 * maxA) dirs.push("z");
  for (let it = 0; it < nu; it++) for (const dir of dirs) smoothLine3(u, f, N, 1, ax, ay, az, dir);
}

function vcycle3A(u, f, N, opts) {
  if (N <= 4) {
    smoothPoint3A(u, f, N, 60, opts.ax, opts.ay, opts.az);
    return;
  }
  const smooth = (uu, ff, Nl, nu) => {
    if (opts.smoother === "point") smoothPoint3A(uu, ff, Nl, nu, opts.ax, opts.ay, opts.az, opts.omega);
    else if (opts.smoother === "line-x") smoothLine3(uu, ff, Nl, nu, opts.ax, opts.ay, opts.az, "x");
    else if (opts.smoother === "line-adaptive") smoothAdaptive3(uu, ff, Nl, nu, opts.ax, opts.ay, opts.az);
    else smoothAlternate3(uu, ff, Nl, nu, opts.ax, opts.ay, opts.az);
  };
  smooth(u, f, N, opts.nu1);
  const r = applyA3A(u, N, new Float64Array(N * N * N), opts.ax, opts.ay, opts.az);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const rc = restrict3(r, N);
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((N >> 1) ** 3);
  vcycle3A(ec, rc, N >> 1, opts);
  const e = prolong3(ec, N);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smooth(u, f, N, opts.nu2);
}

function relResidual3A(u, f, N, ax, ay, az) {
  const r = applyA3A(u, N, new Float64Array(N * N * N), ax, ay, az);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  return norm(r) / norm(f);
}

function mgSolve3A(N, f, opts) {
  const u = new Float64Array(N * N * N);
  const history = [];
  for (let it = 1; it <= opts.maxIter; it++) {
    vcycle3A(u, f, N, { ...opts, nu1: 2, nu2: 2 });
    history.push(relResidual3A(u, f, N, opts.ax, opts.ay, opts.az));
    if (history[history.length - 1] < opts.tol) return { iterations: it, history, converged: true };
  }
  return { iterations: opts.maxIter, history, converged: false };
}

export function runExpRLine({ N = 32, tol = 1e-8, maxIter = 60 } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "isotropic", ax: 1, ay: 1, az: 1 },
    { name: "strong x (1:1e-3:1e-3)", ax: 1, ay: 1e-3, az: 1e-3 },
    { name: "strong y,z (1e-3:1:1)", ax: 1e-3, ay: 1, az: 1 },
  ];
  const rows = [];
  for (const kase of cases) {
    const f = applyA3A(uStar, N, new Float64Array(N * N * N), kase.ax, kase.ay, kase.az);
    for (const smoother of ["point", "line-x", "line-adaptive", "line-alternate"]) {
      const res = mgSolve3A(N, f, { tol, maxIter, ax: kase.ax, ay: kase.ay, az: kase.az, smoother });
      rows.push({
        case: kase.name,
        smoother,
        iterations: res.iterations,
        converged: res.converged,
        finalResidual: res.history[res.history.length - 1],
      });
    }
  }
  return { N, tol, rows };
}

// ---------------------------------------------------------------------------
// Semicoarsening: coarsen only the strong directions (y, z), keeping x at full
// resolution. Transfers act on (k, r) planes for each c.

export function applyADims(u, Nk, Nr, Nc, out, ax, ay, az) {
  const diag = 2 * ax + 2 * ay + 2 * az;
  for (let k = 0; k < Nk; k++) {
    const km = (k - 1 + Nk) % Nk;
    const kp = (k + 1) % Nk;
    for (let r = 0; r < Nr; r++) {
      const rm = (r - 1 + Nr) % Nr;
      const rp = (r + 1) % Nr;
      for (let c = 0; c < Nc; c++) {
        const cm = (c - 1 + Nc) % Nc;
        const cp = (c + 1) % Nc;
        const idx = (k * Nr + r) * Nc + c;
        out[idx] =
          diag * u[idx] -
          ax * (u[(k * Nr + r) * Nc + cm] + u[(k * Nr + r) * Nc + cp]) -
          ay * (u[(k * Nr + rm) * Nc + c] + u[(k * Nr + rp) * Nc + c]) -
          az * (u[(km * Nr + r) * Nc + c] + u[(kp * Nr + r) * Nc + c]);
      }
    }
  }
  return out;
}

function smoothPointDims(u, f, Nk, Nr, Nc, nu, ax, ay, az, omega = 2 / 3) {
  const diag = 2 * ax + 2 * ay + 2 * az;
  const r = new Float64Array(u.length);
  for (let it = 0; it < nu; it++) {
    applyADims(u, Nk, Nr, Nc, r, ax, ay, az);
    for (let i = 0; i < u.length; i++) u[i] += omega * ((f[i] - r[i]) / diag);
  }
}

export let traceTransfers = false;
export function setTraceTransfers(v) {
  traceTransfers = v;
}

export function restrictYZ(r, Nk, Nr, Nc, coarsenK = true) {
  if (traceTransfers) {
    const expected = Nk * Nr * Nc;
    if (r.length !== expected) throw new Error(`restrictYZ: input ${r.length} != expected ${expected} (dims ${Nk}x${Nr}x${Nc})`);
  }
  const Mk = coarsenK ? Nk >> 1 : Nk;
  const Mr = Nr >> 1;
  const rc = new Float64Array(Mk * Mr * Nc);
  const wt = [1, 2, 1];
  for (let K = 0; K < Mk; K++) {
    for (let R = 0; R < Mr; R++) {
      for (let c = 0; c < Nc; c++) {
        let s = 0;
        for (let dk = 0; dk < (coarsenK ? 3 : 1); dk++) {
          for (let dr = 0; dr < 3; dr++) {
            const kk = coarsenK ? (((2 * K - 1 + dk) % Nk + Nk) % Nk) : K;
            const rr = ((2 * R - 1 + dr) % Nr + Nr) % Nr;
            const wk = coarsenK ? wt[dk] : 1;
            s += wk * wt[dr] * r[(kk * Nr + rr) * Nc + c];
          }
        }
        rc[(K * Mr + R) * Nc + c] = s / (coarsenK ? 16 : 4);
      }
    }
  }
  return rc;
}

export function prolongYZ(ec, Nk, Nr, Nc, coarsenK = true) {
  const Mk = coarsenK ? Nk >> 1 : Nk;
  const Mr = Nr >> 1;
  if (traceTransfers) {
    const expected = Mk * Mr * Nc;
    if (ec.length !== expected) throw new Error(`prolongYZ: input ${ec.length} != expected ${expected} (fine dims ${Nk}x${Nr}x${Nc})\n${new Error().stack}`);
  }
  const u = new Float64Array(Nk * Nr * Nc);
  for (let k = 0; k < Nk; k++) {
    // When k is not coarsened the coarse index maps to the fine one exactly.
    const kf = coarsenK ? k / 2 : k;
    const k0 = Math.floor(kf);
    const tk = kf - k0;
    for (let r = 0; r < Nr; r++) {
      const rf = r / 2;
      const r0 = Math.floor(rf);
      const tr = rf - r0;
      for (let c = 0; c < Nc; c++) {
        let s = 0;
        for (let dk = 0; dk < (coarsenK ? 2 : 1); dk++) {
          for (let dr = 0; dr < 2; dr++) {
            const wk = coarsenK ? (dk ? tk : 1 - tk) : 1;
            const wr = dr ? tr : 1 - tr;
            s += wk * wr * ec[((k0 + dk) % Mk * Mr + ((r0 + dr) % Mr)) * Nc + c];
          }
        }
        u[(k * Nr + r) * Nc + c] = s;
      }
    }
  }
  return u;
}

function vcycleSemi(u, f, Nk, Nr, Nc, opts) {
  if (Nr <= 4) {
    smoothPointDims(u, f, Nk, Nr, Nc, 60, opts.ax, opts.ay, opts.az);
    return;
  }
  smoothPointDims(u, f, Nk, Nr, Nc, opts.nu1, opts.ax, opts.ay, opts.az);
  const r = applyADims(u, Nk, Nr, Nc, new Float64Array(u.length), opts.ax, opts.ay, opts.az);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const rc = restrictYZ(r, Nk, Nr, Nc);
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((Nk >> 1) * (Nr >> 1) * Nc);
  vcycleSemi(ec, rc, Nk >> 1, Nr >> 1, Nc, opts);
  const e = prolongYZ(ec, Nk, Nr, Nc);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smoothPointDims(u, f, Nk, Nr, Nc, opts.nu2, opts.ax, opts.ay, opts.az);
}

export function runExpRSemi({ N = 32, tol = 1e-8, maxIter = 60 } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "strong y,z (1e-3:1:1)", ax: 1e-3, ay: 1, az: 1 },
    { name: "isotropic", ax: 1, ay: 1, az: 1 },
  ];
  const rows = [];
  for (const kase of cases) {
    const f = applyA3A(uStar, N, new Float64Array(N * N * N), kase.ax, kase.ay, kase.az);
    const u = new Float64Array(N * N * N);
    const history = [];
    const opts = { ax: kase.ax, ay: kase.ay, az: kase.az, nu1: 2, nu2: 2 };
    for (let it = 1; it <= maxIter; it++) {
      vcycleSemi(u, f, N, N, N, opts);
      const r = applyADims(u, N, N, N, new Float64Array(u.length), kase.ax, kase.ay, kase.az);
      let rn = 0;
      let fn = 0;
      for (let i = 0; i < r.length; i++) {
        rn += (f[i] - r[i]) ** 2;
        fn += f[i] * f[i];
      }
      const rel = Math.sqrt(rn / fn);
      history.push(rel);
      if (rel < tol) {
        rows.push({ case: kase.name, method: "semicoarsening", iterations: it, converged: true, finalResidual: rel });
        break;
      }
      if (it === maxIter) rows.push({ case: kase.name, method: "semicoarsening", iterations: it, converged: false, finalResidual: rel });
    }
    const solve = (usePrecond) => {
      const n = N * N * N;
      const x = new Float64Array(n);
      const r = Float64Array.from(f);
      const mkZ = () => {
        if (!usePrecond) return Float64Array.from(r);
        const t = new Float64Array(n);
        vcycleSemi(t, r, N, N, N, opts);
        return t;
      };
      const z = mkZ();
      const p = Float64Array.from(z);
      let rz = 0;
      for (let i = 0; i < n; i++) rz += r[i] * z[i];
      let nf = 0;
      for (const v of f) nf += v * v;
      nf = Math.sqrt(nf);
      for (let it = 1; it <= 200; it++) {
        const Ap = applyADims(p, N, N, N, new Float64Array(n), kase.ax, kase.ay, kase.az);
        let pAp = 0;
        for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
        const al = rz / pAp;
        for (let i = 0; i < n; i++) {
          x[i] += al * p[i];
          r[i] -= al * Ap[i];
        }
        let rn = 0;
        for (const v of r) rn += v * v;
        rn = Math.sqrt(rn);
        if (rn / nf < tol) return { iterations: it, converged: true, finalResidual: rn / nf };
        const zNew = mkZ();
        let rzN = 0;
        for (let i = 0; i < n; i++) rzN += r[i] * zNew[i];
        const be = rzN / rz;
        rz = rzN;
        for (let i = 0; i < n; i++) p[i] = zNew[i] + be * p[i];
      }
      return { iterations: 200, converged: false, finalResidual: 0 };
    };
    rows.push({ case: kase.name, method: "cg", ...solve(false) });
    rows.push({ case: kase.name, method: "pcg (y,z semicoarsening)", ...solve(true) });
  }
  return { N, tol, rows };
}

// ---------------------------------------------------------------------------
// Galerkin semicoarsening: the coarse operator is A_c = R A P instead of a
// rediscretization with a factor-4 residual scaling, so the un-coarsened x
// direction is scaled correctly.

function makeGalerkinChain(dims0, ax, ay, az, coarsenK = true) {
  const dims = [];
  let [nk, nr, nc] = dims0;
  for (;;) {
    dims.push([nk, nr, nc]);
    if (nr <= 4) break;
    if (coarsenK) nk >>= 1;
    nr >>= 1;
  }
  const apply = (level, u) => {
    if (level === 0) return applyADims(u, dims[0][0], dims[0][1], dims[0][2], new Float64Array(u.length), ax, ay, az);
    const [fk, fr, fc] = dims[level - 1];
    const P = prolongYZ(u, fk, fr, fc, coarsenK);
    const AP = apply(level - 1, P);
    return restrictYZ(AP, fk, fr, fc, coarsenK);
  };
  return { dims, apply, ax, ay, az };
}

function smoothGalerkin(u, f, level, chain, nu, omega = 2 / 3, smoother = "point") {
  const diag = 2 * chain.ax + 2 * chain.ay + 2 * chain.az;
  const [Nk, Nr, Nc] = chain.dims[level];
  const get = (k, r, c) => u[(k * Nr + r) * Nc + c];
  const dcell = chain.diags ? chain.diags[level] : null;
  const diagAt = (k, r, c) => (dcell ? dcell[(k * Nr + r) * Nc + c] : diag);

  const lineSweep = (dir) => {
    const n = dir === "x" ? Nc : dir === "y" ? Nr : Nk;
    const a = dir === "x" ? chain.ax : dir === "y" ? chain.ay : chain.az;
    const lower = new Float64Array(n);
    const dg = new Float64Array(n);
    const upper = new Float64Array(n);
    const rhs = new Float64Array(n);
    if (dir === "x") {
      for (let k = 0; k < Nk; k++) {
        for (let r = 0; r < Nr; r++) {
          for (let c = 0; c < n; c++) {
            lower[c] = -a;
            dg[c] = diag;
            upper[c] = -a;
            rhs[c] = f[(k * Nr + r) * Nc + c] + chain.ay * (get(k, (r - 1 + Nr) % Nr, c) + get(k, (r + 1) % Nr, c)) + chain.az * (get((k - 1 + Nk) % Nk, r, c) + get((k + 1) % Nk, r, c));
          }
          const sol = solveCyclicTridiagonal(lower, dg, upper, rhs);
          for (let c = 0; c < n; c++) u[(k * Nr + r) * Nc + c] = sol[c];
        }
      }
    } else if (dir === "y") {
      for (let k = 0; k < Nk; k++) {
        for (let c = 0; c < Nc; c++) {
          for (let r = 0; r < n; r++) {
            lower[r] = -a;
            dg[r] = diag;
            upper[r] = -a;
            rhs[r] = f[(k * Nr + r) * Nc + c] + chain.ax * (get(k, r, (c - 1 + Nc) % Nc) + get(k, r, (c + 1) % Nc)) + chain.az * (get((k - 1 + Nk) % Nk, r, c) + get((k + 1) % Nk, r, c));
          }
          const sol = solveCyclicTridiagonal(lower, dg, upper, rhs);
          for (let r = 0; r < n; r++) u[(k * Nr + r) * Nc + c] = sol[r];
        }
      }
    } else {
      for (let r = 0; r < Nr; r++) {
        for (let c = 0; c < Nc; c++) {
          for (let k = 0; k < n; k++) {
            lower[k] = -a;
            dg[k] = diag;
            upper[k] = -a;
            rhs[k] = f[(k * Nr + r) * Nc + c] + chain.ax * (get(k, r, (c - 1 + Nc) % Nc) + get(k, r, (c + 1) % Nc)) + chain.ay * (get(k, (r - 1 + Nr) % Nr, c) + get(k, (r + 1) % Nr, c));
          }
          const sol = solveCyclicTridiagonal(lower, dg, upper, rhs);
          for (let k = 0; k < n; k++) u[(k * Nr + r) * Nc + c] = sol[k];
        }
      }
    }
  };

  if (smoother.startsWith("line")) {
    const dirs = smoother === "line-yz" ? ["y", "z"] : smoother === "line-yzx" ? ["y", "z", "x"] : [smoother.slice(-1)];
    for (let it = 0; it < nu; it++) {
      for (const dir of dirs) lineSweep(dir);
    }
    return;
  }
  for (let it = 0; it < nu; it++) {
    const Au = chain.apply(level, u);
    for (let i = 0; i < u.length; i++) {
      const c = i % Nc;
      const r = Math.floor(i / Nc) % Nr;
      const k = Math.floor(i / (Nc * Nr));
      u[i] += omega * ((f[i] - Au[i]) / diagAt(k, r, c));
    }
  }
}
// Exact x-line tridiagonal block of the Galerkin operator, obtained by
// applying the operator to unit vectors.
function exactLineRows(chain, level) {
  const [Nk, Nr, Nc] = chain.dims[level];
  const n = Nk * Nr * Nc;
  const diag = new Float64Array(n);
  const lower = new Float64Array(n);
  const upper = new Float64Array(n);
  for (let idx = 0; idx < n; idx++) {
    const e = new Float64Array(n);
    e[idx] = 1;
    const Ae = chain.apply(level, e);
    const c = idx % Nc;
    diag[idx] = Ae[idx];
    lower[idx] = Ae[idx - c + ((c - 1 + Nc) % Nc)];
    upper[idx] = Ae[idx - c + ((c + 1) % Nc)];
  }
  return { diag, lower, upper };
}

// Line Gauss-Seidel whose row systems are the exact Galerkin line blocks:
// per line, solve A_ll u_new = f - A u_old + A_ll u_old.
function smoothGalerkinRow(u, f, level, chain, nu) {
  const [Nk, Nr, Nc] = chain.dims[level];
  const rows = chain.rows[level];
  for (let it = 0; it < nu; it++) {
    const Au = chain.apply(level, u);
    for (let k = 0; k < Nk; k++) {
      for (let r = 0; r < Nr; r++) {
        const lower = new Float64Array(Nc);
        const dg = new Float64Array(Nc);
        const upper = new Float64Array(Nc);
        const rhs = new Float64Array(Nc);
        for (let c = 0; c < Nc; c++) {
          const idx = (k * Nr + r) * Nc + c;
          lower[c] = rows.lower[idx];
          dg[c] = rows.diag[idx];
          upper[c] = rows.upper[idx];
          const cm = (k * Nr + r) * Nc + ((c - 1 + Nc) % Nc);
          const cp = (k * Nr + r) * Nc + ((c + 1) % Nc);
          const allu = rows.lower[idx] * u[cm] + rows.diag[idx] * u[idx] + rows.upper[idx] * u[cp];
          rhs[c] = f[idx] - Au[idx] + allu;
        }
        const sol = solveCyclicTridiagonal(lower, dg, upper, rhs);
        for (let c = 0; c < Nc; c++) u[(k * Nr + r) * Nc + c] = sol[c];
      }
    }
  }
}

function vcycleGalerkin(u, f, level, chain, opts) {
  const [nk, nr, nc] = chain.dims[level];
  const ck = opts.coarsenK ?? true;
  // Smoother (damped-Jacobi) damping; defaults to the historical fixed 2/3
  // used by the Galerkin/GalerkinExact callers, which pass no omega. Only the
  // GalerkinY omega sweep varies it; the coarsest approximate solve keeps 2/3.
  const omega = opts.omega ?? 2 / 3;
  const diag = 2 * chain.ax + 2 * chain.ay + 2 * chain.az;
  const logIt = (tag) => {
    if (!opts.debugLog) return;
    const Au = chain.apply(level, u);
    let un = 0;
    let rn = 0;
    for (let i = 0; i < u.length; i++) {
      un += u[i] * u[i];
      rn += (f[i] - Au[i]) ** 2;
    }
    let dmax = 0;
    const dd = chain.diags ? chain.diags[level] : null;
    for (let i = 0; i < u.length; i++) dmax = Math.max(dmax, Math.abs(dd ? dd[i] : diag));
    if (!Number.isFinite(Math.sqrt(rn))) {
      let badIdx = -1;
      for (let i = 0; i < u.length; i++) {
        if (!Number.isFinite(f[i]) || !Number.isFinite(Au[i])) {
          badIdx = i;
          break;
        }
      }
      let badU = -1;
      for (let i = 0; i < u.length; i++) if (!Number.isFinite(u[i])) { badU = i; break; }
      opts.debugLog.push({ level, tag: `${tag} BAD`, un: Math.sqrt(un), rn: NaN, dmax, badIdx, fv: badIdx >= 0 ? f[badIdx] : 0, uv: badIdx >= 0 ? u[badIdx] : 0, badU });
      return;
    }
    opts.debugLog.push({ level, tag, un: Math.sqrt(un), rn: Math.sqrt(rn), dmax });
  };
  if (opts.debugLog) opts.debugLog.push({ level, tag: `frame dims=${chain.dims[level].join("x")} u=${u.length} f=${f.length}`, un: 0, rn: 0, dmax: 0 });
  logIt("enter");
  if (nr <= 4) {
    for (let it = 0; it < 60; it++) {
      const Au = chain.apply(level, u);
      for (let i = 0; i < u.length; i++) u[i] += (2 / 3) * ((f[i] - Au[i]) / diag);
    }
    return;
  }
  smoothGalerkin(u, f, level, chain, opts.nu1, omega, opts.smoother);
  logIt("after-presmooth");
  const Au = chain.apply(level, u);
  const r = new Float64Array(u.length);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - Au[i];
  const rc = restrictYZ(r, nk, nr, nc, ck);
  if (opts.debugLog) {
    let rcn = 0;
    let nan = 0;
    for (const v of rc) {
      rcn += v * v;
      if (!Number.isFinite(v)) nan++;
    }
    opts.debugLog.push({ level, tag: `rc nan=${nan}`, un: 0, rn: Math.sqrt(rcn), dmax: 0 });
  }
  const ec = new Float64Array(rc.length);
  if (opts.debugLog) opts.debugLog.push({ level, tag: `recurse ec=${ec.length} rc=${rc.length}`, un: 0, rn: 0, dmax: 0 });
  vcycleGalerkin(ec, rc, level + 1, chain, opts);
  const e = prolongYZ(ec, nk, nr, nc, ck);
  logIt("after-coarse-solve");
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  logIt("after-corrected");
  smoothGalerkin(u, f, level, chain, opts.nu2, omega, opts.smoother);
  logIt("after-postsmooth");
}

export function runExpRSemiGalerkin({ N = 32, tol = 1e-8, maxIter = 60 } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "strong y,z (1e-3:1:1)", ax: 1e-3, ay: 1, az: 1 },
    { name: "isotropic", ax: 1, ay: 1, az: 1 },
  ];
  const rows = [];
  for (const kase of cases) {
    const f = applyA3A(uStar, N, new Float64Array(N * N * N), kase.ax, kase.ay, kase.az);
    const chain = makeGalerkinChain([N, N, N], kase.ax, kase.ay, kase.az);
    for (const smoother of ["point", "line-x", "line-yz"]) {
      const u = new Float64Array(N * N * N);
      for (let it = 1; it <= maxIter; it++) {
        vcycleGalerkin(u, f, 0, chain, { nu1: 2, nu2: 2, smoother });
        const res = relResidual3A(u, f, N, kase.ax, kase.ay, kase.az);
        if (res < tol) {
          rows.push({ case: kase.name, smoother, iterations: it, converged: true, finalResidual: res });
          break;
        }
        if (it === maxIter) rows.push({ case: kase.name, smoother, iterations: it, converged: false, finalResidual: res });
      }
    }
  }
  return { N, tol, rows };
}

// Galerkin semicoarsening with the exact coarse diagonal in the line row
// system (obtained by applying the Galerkin operator to unit vectors at every
// level except the finest, where the diagonal is the analytic 2(ax+ay+az)).
export function runExpRSemiGalerkinExact({ N = 16, tol = 1e-8, maxIter = 60 } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "strong y,z (1e-3:1:1)", ax: 1e-3, ay: 1, az: 1 },
    { name: "isotropic", ax: 1, ay: 1, az: 1 },
  ];
  const rows = [];
  for (const kase of cases) {
    const f = applyA3A(uStar, N, new Float64Array(N * N * N), kase.ax, kase.ay, kase.az);
    const chain = makeGalerkinChain([N, N, N], kase.ax, kase.ay, kase.az);
    chain.diags = chain.dims.map((d, l) => {
      if (l === 0) return null;
      const n = d[0] * d[1] * d[2];
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const e = new Float64Array(n);
        e[i] = 1;
        out[i] = chain.apply(l, e)[i];
      }
      return out;
    });
    chain.rows = chain.dims.map((d, l) => {
      if (l === 0) {
        const n = d[0] * d[1] * d[2];
        return {
          diag: new Float64Array(n).fill(2 * kase.ax + 2 * kase.ay + 2 * kase.az),
          lower: new Float64Array(n).fill(-kase.ax),
          upper: new Float64Array(n).fill(-kase.ax),
        };
      }
      return exactLineRows(chain, l);
    });
    for (const smoother of ["point", "line-yz", "line-x-row"]) {
      const u = new Float64Array(N * N * N);
      for (let it = 1; it <= maxIter; it++) {
        vcycleGalerkin(u, f, 0, chain, { nu1: 2, nu2: 2, smoother });
        const res = relResidual3A(u, f, N, kase.ax, kase.ay, kase.az);
        if (res < tol) {
          rows.push({ case: kase.name, smoother, iterations: it, converged: true, finalResidual: res });
          break;
        }
        if (it === maxIter) rows.push({ case: kase.name, smoother, iterations: it, converged: false, finalResidual: res });
      }
    }
  }
  return { N, tol, rows };
}

// Semicoarsen only y (z stays at full resolution) with the Galerkin operator
// and a point smoother, to check whether coarsening fewer directions helps the
// strong y,z anisotropy case.
export function runExpRSemiGalerkinY({ N = 32, tol = 1e-8, maxIter = 60, omegas = [2 / 3, 1 / 3], exactDiag = false } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "strong y,z (1e-3:1:1)", ax: 1e-3, ay: 1, az: 1 },
    { name: "isotropic", ax: 1, ay: 1, az: 1 },
  ];
  const rows = [];
  for (const kase of cases) {
    const f = applyA3A(uStar, N, new Float64Array(N * N * N), kase.ax, kase.ay, kase.az);
    const chain = makeGalerkinChain([N, N, N], kase.ax, kase.ay, kase.az, false);
    if (exactDiag) {
      chain.diags = chain.dims.map((d, l) => {
        const n = d[0] * d[1] * d[2];
        const out = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const e = new Float64Array(n);
          e[i] = 1;
          out[i] = chain.apply(l, e)[i];
        }
        // The constant nullspace mode has a zero diagonal; clamp like the WMG
        // preconditioner does or the Jacobi divides by zero.
        let mx = 0;
        for (const v of out) mx = Math.max(mx, Math.abs(v));
        for (let i = 0; i < n; i++) out[i] = Math.max(Math.abs(out[i]), 1e-8 * mx);
        return out;
      });
    }
    for (const omega of omegas) {
      const u = new Float64Array(N * N * N);
      const debugLog = [];
      for (let it = 1; it <= maxIter; it++) {
        vcycleGalerkin(u, f, 0, chain, { nu1: 2, nu2: 2, smoother: "point", omega, coarsenK: false, debugLog: exactDiag ? debugLog : undefined });
        const res = relResidual3A(u, f, N, kase.ax, kase.ay, kase.az);
        if (res < tol) {
          rows.push({ case: kase.name, omega, iterations: it, converged: true, finalResidual: res, debugLog });
          break;
        }
        if (it === maxIter) rows.push({ case: kase.name, omega, iterations: it, converged: false, finalResidual: res, debugLog });
      }
    }
  }
  return { N, tol, rows };
}

// Verify that the rediscretised semicoarsening cycle already uses the exact
// diagonal: the operator at every level is the same 5-point stencil, whose
// diagonal is 2(ax+ay+az) by construction. Checked numerically at N=8 by
// applying the operator to all unit vectors.
export function runExpRDiagCheck({ N = 8, ax = 1e-3, ay = 1, az = 1 } = {}) {
  const n = N * N * N;
  const expected = 2 * ax + 2 * ay + 2 * az;
  let maxDev = 0;
  for (let i = 0; i < n; i++) {
    const e = new Float64Array(n);
    e[i] = 1;
    const Ae = applyADims(e, N, N, N, new Float64Array(n), ax, ay, az);
    maxDev = Math.max(maxDev, Math.abs(Ae[i] - expected));
  }
  return { N, expected, maxDeviation: maxDev };
}

// ---------------------------------------------------------------------------
// 3D variable-coefficient Poisson with an x-line smoother. Face coefficients
// ax, ay, az are full 3D arrays; the line solve along x uses the exact row
// coefficients of that operator.

function cellField3(N, fn) {
  const a = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) a[(k * N + r) * N + c] = fn((c + 0.5) / N, (r + 0.5) / N, (k + 0.5) / N);
  return a;
}

export function faceFields3(N, fn) {
  const a = cellField3(N, fn);
  const ax = new Float64Array(N * N * N);
  const ay = new Float64Array(N * N * N);
  const az = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const i = (k * N + r) * N + c;
        ax[i] = 0.5 * (a[i] + a[(k * N + r) * N + ((c + 1) % N)]);
        ay[i] = 0.5 * (a[i] + a[(k * N + ((r + 1) % N)) * N + c]);
        az[i] = 0.5 * (a[i] + a[(((k + 1) % N) * N + r) * N + c]);
      }
    }
  }
  return { a, ax, ay, az };
}

function applyA3Var(u, N, out, ax, ay, az) {
  const N2 = N * N;
  for (let k = 0; k < N; k++) {
    const km = ((k - 1 + N) % N) * N2;
    const kp = ((k + 1) % N) * N2;
    const k0 = k * N2;
    for (let r = 0; r < N; r++) {
      const rm = ((r - 1 + N) % N) * N;
      const rp = ((r + 1) % N) * N;
      const r0 = r * N;
      for (let c = 0; c < N; c++) {
        const cm = (c - 1 + N) % N;
        const cp = (c + 1) % N;
        const i = k0 + r0 + c;
        const e = ax[i];
        const w = ax[k0 + r0 + cm];
        const s = ay[i];
        const n = ay[k0 + rm + c];
        const t = az[i];
        const b = az[km + r0 + c];
        out[i] = (e + w + s + n + t + b) * u[i] - e * u[k0 + r0 + cp] - w * u[k0 + r0 + cm] - s * u[k0 + rp + c] - n * u[k0 + rm + c] - t * u[kp + r0 + c] - b * u[km + r0 + c];
      }
    }
  }
  return out;
}

function diagA3Var(N, ax, ay, az) {
  const N2 = N * N;
  const d = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const i = (k * N + r) * N + c;
        d[i] = ax[i] + ax[(k * N + r) * N + ((c - 1 + N) % N)] + ay[i] + ay[(k * N + ((r - 1 + N) % N)) * N + c] + az[i] + az[(((k - 1 + N) % N) * N + r) * N + c];
      }
    }
  }
  return d;
}

function smoothPointVar(u, f, N, nu, ax, ay, az, diag) {
  const r = new Float64Array(u.length);
  for (let it = 0; it < nu; it++) {
    applyA3Var(u, N, r, ax, ay, az);
    for (let i = 0; i < u.length; i++) u[i] += (2 / 3) * ((f[i] - r[i]) / diag[i]);
  }
}

export function smoothLineXVar(u, f, N, nu, ax, ay, az) {
  const N2 = N * N;
  const lower = new Float64Array(N);
  const dg = new Float64Array(N);
  const upper = new Float64Array(N);
  const rhs = new Float64Array(N);
  for (let it = 0; it < nu; it++) {
    for (let k = 0; k < N; k++) {
      const km = ((k - 1 + N) % N) * N2;
      const kp = ((k + 1) % N) * N2;
      for (let r = 0; r < N; r++) {
        const rm = ((r - 1 + N) % N) * N;
        const rp = ((r + 1) % N) * N;
        for (let c = 0; c < N; c++) {
          const i = (k * N + r) * N + c;
          const cm = (c - 1 + N) % N;
          const cp = (c + 1) % N;
          lower[c] = -ax[(k * N + r) * N + cm];
          upper[c] = -ax[i];
          dg[c] = ax[i] + ax[(k * N + r) * N + cm] + ay[i] + ay[k * N * N + rm + c] + az[i] + az[km + r * N + c];
          rhs[c] = f[i] + ay[i] * u[k * N * N + rp + c] + ay[k * N * N + rm + c] * u[k * N * N + rm + c] + az[i] * u[kp + r * N + c] + az[km + r * N + c] * u[km + r * N + c];
        }
        const x = solveCyclicTridiagonal(lower, dg, upper, rhs);
        for (let c = 0; c < N; c++) u[(k * N + r) * N + c] = x[c];
      }
    }
  }
}

function coarsenFaces3(ax, ay, az, N) {
  const M = N >> 1;
  const axc = new Float64Array(M * M * M);
  const ayc = new Float64Array(M * M * M);
  const azc = new Float64Array(M * M * M);
  for (let K = 0; K < M; K++) {
    for (let R = 0; R < M; R++) {
      for (let C = 0; C < M; C++) {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (let dk = 0; dk < 2; dk++) {
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              sx += ax[(((2 * K + dk) * N + 2 * R + dr) * N + (2 * C + 1))];
              sy += ay[(((2 * K + dk) * N + (2 * R + 1)) * N + 2 * C + dc)];
              sz += az[(((2 * K + 1) * N + 2 * R + dr) * N + 2 * C + dc)];
            }
          }
        }
        const i = (K * M + R) * M + C;
        axc[i] = sx / 4;
        ayc[i] = sy / 4;
        azc[i] = sz / 4;
      }
    }
  }
  return { ax: axc, ay: ayc, az: azc };
}

function vcycle3Var(u, f, level, levels, opts) {
  const { N, ax, ay, az, diag } = levels[level];
  if (N <= 4) {
    smoothPointVar(u, f, N, 60, ax, ay, az, diag);
    return;
  }
  if (opts.smoother === "line-x") smoothLineXVar(u, f, N, opts.nu1, ax, ay, az);
  else smoothPointVar(u, f, N, opts.nu1, ax, ay, az, diag);
  const r = applyA3Var(u, N, new Float64Array(N * N * N), ax, ay, az);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - r[i];
  const rc = restrict3(r, N);
  for (let i = 0; i < rc.length; i++) rc[i] *= 4;
  const ec = new Float64Array((N >> 1) ** 3);
  vcycle3Var(ec, rc, level + 1, levels, opts);
  const e = prolong3(ec, N);
  const wc = opts.omegaC ?? 1;
  const wx = opts.omegaX ?? 1;
  if (wx !== 1) {
    // Direction-aware damping: damp only the x-high-frequency part of the
    // coarse correction, e - (1 - wx) * HP_x(e), with HP_x the 1D x high-pass.
    for (let k = 0; k < N; k++) {
      const k0 = k * N * N;
      for (let r = 0; r < N; r++) {
        const r0 = k0 + r * N;
        for (let c = 0; c < N; c++) {
          const i = r0 + c;
          const left = r0 + ((c - 1 + N) % N);
          const right = r0 + ((c + 1) % N);
          const hp = (2 * e[i] - e[left] - e[right]) / 4;
          e[i] -= (1 - wx) * hp;
        }
      }
    }
  }
  for (let i = 0; i < u.length; i++) u[i] += wc * e[i];
  if (opts.smoother === "line-x") smoothLineXVar(u, f, N, opts.nu2, ax, ay, az);
  else smoothPointVar(u, f, N, opts.nu2, ax, ay, az, diag);
}

export function runExpRVarCoeff({ N = 32, tol = 1e-8, maxIter = 60, nu = 2, omegaC = 1, omegaX = 1 } = {}) {
  const uStar = exactSolution3(N);
  const cases = [
    { name: "smooth a (isotropic)", fn: (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z), sz: 1 },
    { name: "smooth a, strong x", fn: (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z), sz: 1e-2 },
  ];
  const rows = [];
  for (const kase of cases) {
    const { ax, ay, az } = faceFields3(N, kase.fn);
    for (let i = 0; i < az.length; i++) az[i] *= kase.sz;
    const f = applyA3Var(uStar, N, new Float64Array(N * N * N), ax, ay, az);
    const levels = [];
    {
      let axL = ax;
      let ayL = ay;
      let azL = az;
      let n = N;
      for (;;) {
        levels.push({ N: n, ax: axL, ay: ayL, az: azL, diag: diagA3Var(n, axL, ayL, azL) });
        if (n <= 4) break;
        ({ ax: axL, ay: ayL, az: azL } = coarsenFaces3(axL, ayL, azL, n));
        n >>= 1;
      }
    }
    for (const smoother of ["point", "line-x"]) {
      const u = new Float64Array(N * N * N);
      let done = false;
      for (let it = 1; it <= maxIter && !done; it++) {
        vcycle3Var(u, f, 0, levels, { smoother, nu1: nu, nu2: nu, omegaC, omegaX });
        const r = applyA3Var(u, N, new Float64Array(u.length), ax, ay, az);
        let rn = 0;
        let fn2 = 0;
        for (let i = 0; i < r.length; i++) {
          rn += (f[i] - r[i]) ** 2;
          fn2 += f[i] * f[i];
        }
        const res = Math.sqrt(rn / fn2);
        if (res < tol) {
          rows.push({ case: kase.name, smoother, iterations: it, converged: true, finalResidual: res });
          done = true;
        } else if (it === maxIter) {
          rows.push({ case: kase.name, smoother, iterations: it, converged: false, finalResidual: res });
        }
      }
    }
  }
  return { N, rows };
}


// Diagnostic re-implementation of the 3D variable-coefficient semicoarsening
// V-cycle: prints per-level norms and operator scale so the NaN can be located.
export function runExpRSemiVCDebug({ N = 16, azScale = 1e-2 } = {}) {
  const aFn = (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
  const base = faceFields3(N, aFn);
  const levels = [];
  {
    let axL = base.ax;
    let ayL = base.ay;
    let azL = Float64Array.from(base.az, (v) => v * azScale);
    let nk = N;
    let nr = N;
    let nc = N;
    for (;;) {
      levels.push({ Nk: nk, Nr: nr, Nc: nc, ax: axL, ay: ayL, az: azL });
      if (nr <= 4) break;
      const Mk = nk >> 1;
      const Mr = nr >> 1;
      const axc = new Float64Array(Mk * Mr * nc);
      const ayc = new Float64Array(Mk * Mr * nc);
      const azc = new Float64Array(Mk * Mr * nc);
      for (let K = 0; K < Mk; K++) {
        for (let R = 0; R < Mr; R++) {
          for (let C = 0; C < nc; C++) {
            let sx = 0;
            let sy = 0;
            let sz = 0;
            for (let dk = 0; dk < 2; dk++) {
              for (let dr = 0; dr < 2; dr++) {
                sx += axL[((2 * K + dk) * nr + 2 * R + dr) * nc + C];
              }
            }
            // x is not coarsened: the y/z faces at coarse column C are the
            // fine faces at the same column C.
            for (let dk = 0; dk < 2; dk++) sy += ayL[((2 * K + dk) * nr + 2 * R + 1) * nc + C];
            for (let dr = 0; dr < 2; dr++) sz += azL[((2 * K + 1) * nr + 2 * R + dr) * nc + C];
            const i = (K * Mr + R) * nc + C;
            axc[i] = sx / 4;
            ayc[i] = sy / 2;
            azc[i] = sz / 2;
          }
        }
      }
      axL = axc;
      ayL = ayc;
      azL = azc;
      nk = Mk;
      nr = Mr;
    }
  }

  const applyAt = (level, u) => {
    if (level === 0) return applyAVCDims(u, N, N, N, new Float64Array(u.length), base.ax, base.ay, Float64Array.from(base.az, (v) => v * azScale));
    const L = levels[level - 1];
    const P = prolongYZ(u, L.Nk, L.Nr, L.Nc);
    const AP = applyAt(level - 1, P);
    return restrictYZ(AP, L.Nk, L.Nr, L.Nc);
  };

  const norm = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0));

  const x0 = new Float64Array(N * N * N);
  for (let k = 0; k < N; k++) for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) x0[(k * N + r) * N + c] = Math.sin((2 * Math.PI * (c + 0.5)) / N) * Math.cos((2 * Math.PI * (r + 0.5)) / N) + 0.5 * Math.sin((4 * Math.PI * (k + 0.5)) / N);
  const f = applyAt(0, x0);

  let logging = true;
  const log = [];
  {
    const bad = (a) => {
      let cnt = 0;
      let first = -1;
      for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(a[i])) {
          cnt++;
          if (first < 0) first = i;
        }
      }
      return `${cnt}${first >= 0 ? "@" + first : ""}`;
    };
    for (let l = 0; l < levels.length; l++) {
      const L = levels[l];
      log.push({ level: l, tag: `facesNaN ax=${bad(L.ax)} ay=${bad(L.ay)} az=${bad(L.az)} dims=${L.Nk}x${L.Nr}x${L.Nc}`, u: 0, Au: 0, scale: 0 });
    }
  }
  const report = (level, tag, uu) => {
    const Au = applyAt(level, uu);
    const un = norm(uu);
    const an = norm(Au);
    if (logging) log.push({ level, tag, u: un, Au: an, scale: an / Math.max(un, 1e-300) });
    if (!Number.isFinite(un) || !Number.isFinite(an)) return false;
    return true;
  };

  const vc = (uu, ff, level) => {
    const L = levels[level];
    if (!report(level, "enter", uu)) return;
    if (L.Nr <= 4) return;
    // one x-line sweep using the level faces and the rediscretised row
    {
      const { Nk, Nr, Nc, ax, ay, az } = L;
      const lower = new Float64Array(Nc);
      const dg = new Float64Array(Nc);
      const upper = new Float64Array(Nc);
      const rhs = new Float64Array(Nc);
      let shown = false;
      for (let k = 0; k < Nk; k++) {
        for (let r = 0; r < Nr; r++) {
          for (let c = 0; c < Nc; c++) {
            const i = (k * Nr + r) * Nc + c;
            const cm = (c - 1 + Nc) % Nc;
            const iL = (k * Nr + r) * Nc + cm;
            const iU = (k * Nr + ((r + 1) % Nr)) * Nc + c;
            const iD = (k * Nr + ((r - 1 + Nr) % Nr)) * Nc + c;
            const iF = (((k + 1) % Nk) * Nr + r) * Nc + c;
            const iB = (((k - 1 + Nk) % Nk) * Nr + r) * Nc + c;
            lower[c] = -ax[iL];
            upper[c] = -ax[i];
            dg[c] = ax[i] + ax[iL] + ay[i] + ay[iD] + az[i] + az[iB];
            rhs[c] = ff[i] + ay[i] * uu[iU] + ay[iD] * uu[iD] + az[i] * uu[iF] + az[iB] * uu[iB];
          }
          const x = solveCyclicTridiagonal(lower, dg, upper, rhs);
          if (!shown && Number.isNaN(x[0])) {
            shown = true;
            console.log("  NaN row at k=" + k + " r=" + r);
            console.log("   lower", Array.from(lower).map((v) => v.toFixed(3)).join(","));
            console.log("   diag ", Array.from(dg).map((v) => v.toFixed(3)).join(","));
            console.log("   upper", Array.from(upper).map((v) => v.toFixed(3)).join(","));
            console.log("   rhs  ", Array.from(rhs).map((v) => v.toExponential(1)).join(","));
          }
          for (let c = 0; c < Nc; c++) uu[(k * Nr + r) * Nc + c] = x[c];
        }
      }
    }
    if (!report(level, "smoothed", uu)) return;
    const Au = applyAt(level, uu);
    const r = new Float64Array(uu.length);
    for (let i = 0; i < r.length; i++) r[i] = ff[i] - Au[i];
    const rc = restrictYZ(r, L.Nk, L.Nr, L.Nc);
    const ec = new Float64Array(rc.length);
    vc(ec, rc, level + 1);
    const e = prolongYZ(ec, L.Nk, L.Nr, L.Nc);
    for (let i = 0; i < uu.length; i++) uu[i] += e[i];
    if (!report(level, "corrected", uu)) return;
  };

  const u = new Float64Array(N * N * N);
  const residuals = [];
  for (let cyc = 0; cyc < 60; cyc++) {
    vc(u, f, 0);
    logging = false;
    const Au = applyAt(0, u);
    let rn = 0;
    let fn2 = 0;
    for (let i = 0; i < u.length; i++) {
      rn += (f[i] - Au[i]) ** 2;
      fn2 += f[i] * f[i];
    }
    residuals.push(Math.sqrt(rn / fn2));
  }
  const itersToTol = residuals.findIndex((r) => r < 1e-8) + 1;
  return {
    N,
    levels: levels.map((L) => [L.Nk, L.Nr, L.Nc]),
    log,
    residualsAt: residuals.filter((_, i) => i % 10 === 0),
    itersToTol: itersToTol || null,
  };
}

function applyAVCDims(u, Nk, Nr, Nc, out, ax, ay, az) {
  for (let k = 0; k < Nk; k++) {
    const km = (k - 1 + Nk) % Nk;
    const kp = (k + 1) % Nk;
    for (let r = 0; r < Nr; r++) {
      const rm = (r - 1 + Nr) % Nr;
      const rp = (r + 1) % Nr;
      for (let c = 0; c < Nc; c++) {
        const i = (k * Nr + r) * Nc + c;
        const cm = (c - 1 + Nc) % Nc;
        const cp = (c + 1) % Nc;
        const iL = (k * Nr + r) * Nc + cm;
        const iR = (k * Nr + r) * Nc + cp;
        const iU = (k * Nr + rp) * Nc + c;
        const iD = (k * Nr + rm) * Nc + c;
        const iB = (km * Nr + r) * Nc + c;
        const iF = (kp * Nr + r) * Nc + c;
        out[i] =
          (ax[i] + ax[iL] + ay[i] + ay[iD] + az[i] + az[iB]) * u[i] -
          ax[i] * u[iR] - ax[iL] * u[iL] -
          ay[i] * u[iU] - ay[iD] * u[iD] -
          az[i] * u[iF] - az[iB] * u[iB];
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Wavelet-coarse-space preconditioner for the 3D variable-coefficient operator:
// one V-cycle in the Haar coefficient space with Galerkin blocks, used inside
// conjugate gradients.

export function runExpRWMGPCG({ N = 16, tol = 1e-8, maxIter = 200, nu = 2, omega = 2 / 3, amp = 0.8, diagMode = "closed-form", probes = 16, azScale = 1e-2 } = {}) {
  let seed = 12345;
  const rand = () => {
    seed ^= seed << 13;
    seed >>>= 0;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    seed >>>= 0;
    return seed / 4294967296;
  };
  const aFn = (x, y, z) => 1 + amp * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
  const base = faceFields3(N, aFn);
  const ax0 = base.ax;
  const ay0 = base.ay;
  const az0 = Float64Array.from(base.az, (v) => v * azScale); // strong x by default
  // Same broadband right-hand side as the constant-coefficient comparison.
  const f = Float64Array.from({ length: N * N * N }, (_, i) => Math.sin(i * 0.7548776662) + 0.3 * Math.cos(i * 0.3141));
  {
    let fm = 0;
    for (const v of f) fm += v;
    fm /= f.length;
    for (let i = 0; i < f.length; i++) f[i] -= fm;
  }
  const dims = [N, N, N];
  const Ahat = (v) => mwtND(applyA3Var(imwtND(v, dims, HAAR.h), N, new Float64Array(v.length), ax0, ay0, az0), dims, HAAR.h);
  const fHat = mwtND(f, dims, HAAR.h);


  const applyLevel = (level, v) => {
    const M = N >> level;
    const full = new Float64Array(N * N * N);
    for (let k = 0; k < M; k++) for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) full[(k * N + r) * N + c] = v[(k * M + r) * M + c];
    const res = Ahat(full);
    const out = new Float64Array(M * M * M);
    for (let k = 0; k < M; k++) for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) out[(k * M + r) * M + c] = res[(k * N + r) * N + c];
    return out;
  };

  const vc = (u, rhs, level) => {
    const M = N >> level;
    const n = M * M * M;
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
    const rc = new Float64Array(half * half * half);
    for (let k = 0; k < half; k++) for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) rc[(k * half + r) * half + c] = rhs[(k * M + r) * M + c] - Au[(k * M + r) * M + c];
    const ec = new Float64Array(half * half * half);
    vc(ec, rc, level + 1);
    for (let k = 0; k < half; k++) for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) u[(k * M + r) * M + c] += ec[(k * half + r) * half + c];
    for (let q = 0; q < nu; q++) {
      const Au2 = applyLevel(level, u);
      for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au2[i]) / dg[i]);
    }
  };

  // Exact Galerkin diagonal at every level: the smoother is then symmetric
  // and the V-cycle is a valid SPD preconditioner.
  const dgFull = exactHaarDiagonal3(N, ax0, ay0, az0);
  const diags = [];
  for (let level = 0; ; level++) {
    const M = N >> level;
    const n = M * M * M;
    let dg = new Float64Array(n);
    for (let k = 0; k < M; k++) for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) dg[(k * M + r) * M + c] = dgFull[(k * N + r) * N + c];
    if (diagMode === "stochastic") {
      // Hutchinson estimator: diag(A) ~ E[(A z) o z] with Rademacher z.
      dg = new Float64Array(n);
      for (let p = 0; p < probes; p++) {
        const z = new Float64Array(n);
        for (let i = 0; i < n; i++) z[i] = rand() < 0.5 ? -1 : 1;
        const Az = applyLevel(level, z);
        for (let i = 0; i < n; i++) dg[i] += (Az[i] * z[i]) / probes;
      }
    } else if (level === 0 && diagMode !== "exact-all") {
      // Probe-based diagonal: exact constant-operator class values scaled by
      // the local average of the coefficient field over each support (exact
      // when the coefficient field is constant).
      const aImg = base.a;
      const levels = Math.log2(N);
      const constAhat = (v) => mwtND(applyA3(imwtND(v, dims, HAAR.h), N), dims, HAAR.h);
      dg = new Float64Array(N * N * N);
      const probe = (idx) => {
        const e = new Float64Array(N * N * N);
        e[idx] = 1;
        return constAhat(e)[idx];
      };
      for (let L = 0; L < levels; L++) {
        const ML = N >> L;
        const half = ML >> 1;
        const s = 2 ** (L + 1);
        const offs = [];
        for (let dk = 0; dk < 2; dk++) {
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              if (!dk && !dr && !dc) continue;
              const idx = ((dk ? half : 0) * N + (dr ? half : 0)) * N + (dc ? half : 0);
              offs.push({ dk, dr, dc, val: probe(idx) });
            }
          }
        }
        for (let k = 0; k < ML; k++) {
          for (let r = 0; r < ML; r++) {
            for (let c = 0; c < ML; c++) {
              const dk = k >= half ? 1 : 0;
              const dr = r >= half ? 1 : 0;
              const dc = c >= half ? 1 : 0;
              if (!dk && !dr && !dc) continue;
              const o = offs.find((q) => q.dk === dk && q.dr === dr && q.dc === dc);
              let sa = 0;
              let cnt = 0;
              for (let kk = 0; kk < s; kk++) {
                for (let rr = 0; rr < s; rr++) {
                  for (let cc = 0; cc < s; cc++) {
                    sa += aImg[(((k * s + kk) % N) * N + ((r * s + rr) % N)) * N + ((c * s + cc) % N)];
                    cnt++;
                  }
                }
              }
              dg[(k * N + r) * N + c] = o.val * (sa / cnt);
            }
          }
        }
      }
      const K = N >> levels;
      const dApp = probe(0);
      let sa = 0;
      let cnt = 0;
      for (let k = 0; k < K; k++) for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) {
        sa += aImg[(k * N + r) * N + c];
        cnt++;
      }
      for (let k = 0; k < K; k++) for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) dg[(k * N + r) * N + c] = dApp * (sa / cnt);
    } else {
      dg = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const e = new Float64Array(n);
        e[i] = 1;
        dg[i] = applyLevel(level, e)[i];
      }
    }
    // Guard against tiny or non-positive diagonals.
    let mx = 0;
    for (const v of dg) mx = Math.max(mx, Math.abs(v));
    for (let i = 0; i < dg.length; i++) dg[i] = Math.max(Math.abs(dg[i]), 1e-8 * mx);
    diags.push(dg);
    if (M <= 4) break;
  }

  const precond = (r) => {
    const u = new Float64Array(N * N * N);
    vc(u, r, 0);
    return u;
  };

  const solve = (usePrecond) => {
    const n = N * N * N;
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
      // Periodic true-residual restart: the recursive residual can drift when
      // the preconditioner is ill conditioned.
      if (usePrecond && it % 25 === 0) {
        const xtrue = Ahat(x);
        let drift = 0;
        let trueNorm = 0;
        const rTrue = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          rTrue[i] = fHat[i] - xtrue[i];
          drift += (rTrue[i] - r[i]) ** 2;
          trueNorm += rTrue[i] * rTrue[i];
        }
        if (Math.sqrt(drift) > 0.5 * Math.sqrt(trueNorm)) {
          r.set(rTrue);
          const zr = precond(r);
          rz = dot(r, zr);
          p.set(zr);
        }
      }
    }
    return { iterations: maxIter, converged: false, finalResidual: norm(r) / nf };
  };

  const cg = solve(false);
  const pcg = solve(true);
  return { N, rows: [{ method: "cg", ...cg }, { method: "wmg-pcg", ...pcg }] };
}

// SPD WMG preconditioner for the 3D constant-coefficient Poisson problem, to
// isolate whether the degradation with N is specific to varying coefficients.
export function runExpRWMGPCGConst({ N = 16, tol = 1e-8, maxIter = 200, nu = 2, omega = 2 / 3 } = {}) {
  // Broadband right-hand side: A u* with a smooth u* has only a few modes and
  // makes plain CG converge in a handful of iterations.
  const f = Float64Array.from({ length: N * N * N }, (_, i) => Math.sin(i * 0.7548776662) + 0.3 * Math.cos(i * 0.3141));
  let fm = 0;
  for (const v of f) fm += v;
  fm /= f.length;
  for (let i = 0; i < f.length; i++) f[i] -= fm;
  const dims = [N, N, N];
  const Ahat = (v) => mwtND(applyA3(imwtND(v, dims, HAAR.h), N), dims, HAAR.h);
  const fHat = mwtND(f, dims, HAAR.h);
  const applyLevel = (level, v) => {
    const M = N >> level;
    const full = new Float64Array(N * N * N);
    for (let k = 0; k < M; k++) for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) full[(k * N + r) * N + c] = v[(k * M + r) * M + c];
    const res = Ahat(full);
    const out = new Float64Array(M * M * M);
    for (let k = 0; k < M; k++) for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) out[(k * M + r) * M + c] = res[(k * N + r) * N + c];
    return out;
  };
  const diags = [];
  for (let level = 0; ; level++) {
    const M = N >> level;
    const n = M * M * M;
    const dg = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const e = new Float64Array(n);
      e[i] = 1;
      dg[i] = applyLevel(level, e)[i];
    }
    diags.push(dg);
    if (M <= 4) break;
  }
  const vc = (u, rhs, level) => {
    const M = N >> level;
    const n = M * M * M;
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
    const rc = new Float64Array(half * half * half);
    for (let k = 0; k < half; k++) for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) rc[(k * half + r) * half + c] = rhs[(k * M + r) * M + c] - Au[(k * M + r) * M + c];
    const ec = new Float64Array(half * half * half);
    vc(ec, rc, level + 1);
    for (let k = 0; k < half; k++) for (let r = 0; r < half; r++) for (let c = 0; c < half; c++) u[(k * M + r) * M + c] += ec[(k * half + r) * half + c];
    for (let q = 0; q < nu; q++) {
      const Au2 = applyLevel(level, u);
      for (let i = 0; i < n; i++) u[i] += omega * ((rhs[i] - Au2[i]) / dg[i]);
    }
  };
  const precond = (r) => {
    const u = new Float64Array(N * N * N);
    vc(u, r, 0);
    return u;
  };
  const solve = (usePrecond) => {
    const n = N * N * N;
    const x = new Float64Array(n);
    const r = Float64Array.from(fHat);
    const z = usePrecond ? precond(r) : Float64Array.from(r);
    const p = Float64Array.from(z);
    const Ap = new Float64Array(n);
    let rz = dot(r, z);
    const nf = norm(fHat);
    for (let it = 1; it <= maxIter; it++) {
      Ap.set(Ahat(p));
      let pAp = dot(p, Ap);
      if (!(pAp > 0) || !(rz > 0)) {
        p.set(z);
        Ap.set(Ahat(p));
        pAp = dot(p, Ap);
        rz = dot(r, z);
        if (!(pAp > 0) || !(rz > 0)) return { iterations: it, converged: false, finalResidual: norm(r) / nf, breakdown: true };
      }
      const alpha = rz / pAp;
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
  // Warm-up, then time both solves (Issue #12: does the iteration reduction
  // translate into wall-clock saving in 3D too?).
  {
    const u = new Float64Array(N * N * N);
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

// ---------------------------------------------------------------------------
// Direct construction of the Haar-basis diagonal of the variable-coefficient
// operator from the face coefficients. For a Haar wavelet psi (L2 normalised,
// support s^3, |psi| = s^-3/2) the discrete energy is
//   <A psi, psi> = sum_faces a_f (psi_i - psi_j)^2
//                 = a^2 ( sum_boundary a_f + 4 sum_internal a_f )
// because psi jumps by a at the support boundary and by 2a across the
// internal interface between its + and - octants. Plane sums come from 2D
// prefix sums per face index, so the whole diagonal costs O(N^3).

function planePrefix(faces, N, axis) {
  // axis 0: x-faces (plane at fixed c, sum over r,k)
  // axis 1: y-faces (plane at fixed r, sum over c,k)
  // axis 2: z-faces (plane at fixed k, sum over r,c)
  const P = new Float64Array(N * N * N);
  for (let f = 0; f < N; f++) {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const v =
          axis === 0
            ? faces[((j * N + i) * N) + f]
            : axis === 1
              ? faces[(j * N + f) * N + i]
              : faces[(f * N + i) * N + j];
        const pi = i > 0 ? P[(f * N + i - 1) * N + j] : 0;
        const pj = j > 0 ? P[(f * N + i) * N + j - 1] : 0;
        const pij = i > 0 && j > 0 ? P[(f * N + i - 1) * N + j - 1] : 0;
        P[(f * N + i) * N + j] = v + pi + pj - pij;
      }
    }
  }
  return P;
}

function planeRect(P, N, f, i0, lenI, j0, lenJ) {
  const fw = ((f % N) + N) % N;
  const split = (start, len) => {
    const a = ((start % N) + N) % N;
    const end = a + len;
    return end <= N ? [[a, len]] : [[a, N - a], [0, end - N]];
  };
  const rect = (a0, al, b0, bl) => {
    const at = (i, j) => (i <= 0 || j <= 0 ? 0 : P[(fw * N + i - 1) * N + j - 1]);
    const ae = a0 + al;
    const be = b0 + bl;
    return at(ae, be) - at(a0, be) - at(ae, b0) + at(a0, b0);
  };
  let total = 0;
  for (const [a0, al] of split(i0, lenI)) {
    for (const [b0, bl] of split(j0, lenJ)) total += rect(a0, al, b0, bl);
  }
  return total;
}

export function exactHaarDiagonal3(N, ax, ay, az) {
  const Pax = planePrefix(ax, N, 0);
  const Pay = planePrefix(ay, N, 1);
  const Paz = planePrefix(az, N, 2);
  const dg = new Float64Array(N * N * N);
  const levels = Math.log2(N);
  // Level of each axis component from its position: the detail region at level
  // L is [N>>(L+1), N>>L), and positions below are approximation at the top.
  const levelOf = (pos) => {
    for (let L = 0; L < levels; L++) if (pos >= N >> (L + 1) && pos < N >> L) return L;
    return levels;
  };
  for (let k = 0; k < N; k++) {
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const Lx = levelOf(c);
        const Ly = levelOf(r);
        const Lz = levelOf(k);
        if (Lx === levels && Ly === levels && Lz === levels) continue; // final approximation: null space
        const sx = Lx === levels ? N : 2 ** (Lx + 1);
        const sy = Ly === levels ? N : 2 ** (Ly + 1);
        const sz = Lz === levels ? N : 2 ** (Lz + 1);
        const ox = Lx === levels ? 0 : (c - (N >> (Lx + 1))) * sx;
        const oy = Ly === levels ? 0 : (r - (N >> (Ly + 1))) * sy;
        const oz = Lz === levels ? 0 : (k - (N >> (Lz + 1))) * sz;
        const a2 = 1 / (sx * sy * sz);
        // Boundary (jump a) on axes whose support does not wrap.
        let bd = 0;
        if (sx < N) bd += planeRect(Pax, N, ox - 1, oy, sy, oz, sz) + planeRect(Pax, N, ox + sx - 1, oy, sy, oz, sz);
        if (sy < N) bd += planeRect(Pay, N, oy - 1, ox, sx, oz, sz) + planeRect(Pay, N, oy + sy - 1, ox, sx, oz, sz);
        if (sz < N) bd += planeRect(Paz, N, oz - 1, oy, sy, ox, sx) + planeRect(Paz, N, oz + sz - 1, oy, sy, ox, sx);
        // Internal interfaces (jump 2a) along detail axes.
        let inter = 0;
        if (Lx < levels) inter += planeRect(Pax, N, ox + (sx >> 1) - 1, oy, sy, oz, sz);
        if (Ly < levels) inter += planeRect(Pay, N, oy + (sy >> 1) - 1, ox, sx, oz, sz);
        if (Lz < levels) inter += planeRect(Paz, N, oz + (sz >> 1) - 1, oy, sy, ox, sx);
        // Wrapping support: the coincident faces are interfaces (jump 2a).
        if (sx === N && Lx < levels) inter += planeRect(Pax, N, ox - 1, oy, sy, oz, sz);
        if (sy === N && Ly < levels) inter += planeRect(Pay, N, oy - 1, ox, sx, oz, sz);
        if (sz === N && Lz < levels) inter += planeRect(Paz, N, oz - 1, oy, sy, ox, sx);
        dg[(k * N + r) * N + c] = a2 * (bd + 4 * inter);
      }
    }
  }
  return dg;
}
// Smallest eigenvalue of the level-1 Galerkin operator, to test whether
// y-only coarsening makes it indefinite (a likely cause of the NaN).
export function runExpRMinEig({ N = 8, ax = 1e-3, ay = 1, az = 1 } = {}) {
  const out = [];
  for (const coarsenK of [true, false]) {
    const chain = makeGalerkinChain([N, N, N], ax, ay, az, coarsenK);
    const d = chain.dims[1];
    const n = d[0] * d[1] * d[2];
    const A = Array.from({ length: n }, () => new Float64Array(n));
    for (let j = 0; j < n; j++) {
      const e = new Float64Array(n);
      e[j] = 1;
      const Ae = chain.apply(1, e);
      for (let i = 0; i < n; i++) A[i][j] = Ae[i];
    }
    let asym = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) asym = Math.max(asym, Math.abs(A[i][j] - A[j][i]));
    const { values } = eigenSym(A);
    const sorted = [...values].sort((a, b) => a - b);
    out.push({
      asym,
      coarsenK,
      dims: d,
      n,
      minEig: sorted[0],
      maxEig: sorted[sorted.length - 1],
      negativeCount: sorted.filter((v) => v < -1e-10).length,
    });
  }
  return { N, out };
}

// Numerical adjoint check of the y-only transfer pair at N=8:
// <R r, x> vs (1/4) <r, P x>. If they differ, the Galerkin operator R A P is
// not guaranteed to be PSD.
export function runExpRAdjointCheck({ N = 8 } = {}) {
  // Deterministic, uncorrelated test vectors.
  const fine = Float64Array.from({ length: N * N * N }, (_, i) => Math.sin(i * 0.7) + 0.3 * Math.cos(i * 0.13));
  const coarse = Float64Array.from({ length: N * (N >> 1) * N }, (_, i) => Math.cos(i * 0.31) - 0.2 * Math.sin(i * 0.11));
  const out = [];
  for (const coarsenK of [true, false]) {
    const Rr = restrictYZ(fine, N, N, N, coarsenK);
    const Px = prolongYZ(coarse, N, N, N, coarsenK);
    let lhs = 0;
    for (let i = 0; i < Rr.length; i++) lhs += Rr[i] * coarse[i];
    let rhs = 0;
    for (let i = 0; i < fine.length; i++) rhs += fine[i] * Px[i];
    out.push({ coarsenK, lhs, rhsQuarter: rhs / 4, ratio: lhs / (rhs / 4) });
  }
  return { N, out };
}

// Extract the effective 1D stencils of the y-only transfer pair for N=8.
export function runExpRTransferProbe({ N = 8 } = {}) {
  const rows = [];
  const coarseLen = N * (N >> 1) * N;
  for (let R = 0; R < N / 2; R++) {
    const x = new Float64Array(coarseLen);
    x[(0 * (N >> 1) + R) * N + 0] = 1;
    const Px = prolongYZ(x, N, N, N, false);
    const rWeights = [];
    for (let d = -1; d <= 1; d++) {
      const fine = new Float64Array(N * N * N);
      fine[(0 * N + ((2 * R + d + N) % N)) * N + 0] = 1;
      const Rr = restrictYZ(fine, N, N, N, false);
      rWeights.push(Rr[(0 * (N >> 1) + R) * N + 0]);
    }
    rows.push({
      R,
      rWeights,
      pWeights: [Px[((2 * R - 1 + N) % N) * N], Px[(2 * R) * N], Px[((2 * R + 1) % N) * N]],
    });
  }
  return { N, rows };
}

// Entrywise comparison of restrictYZ(fine) with 0.5 * P^T fine, where P^T is
// written explicitly as r[2R] + 0.5 (r[2R-1] + r[2R+1]) along y.
export function runExpRAdjointEntrywise({ N = 8 } = {}) {
  const fine = Float64Array.from({ length: N * N * N }, (_, i) => Math.sin(i * 0.7) + 0.3 * Math.cos(i * 0.13));
  const Rr = restrictYZ(fine, N, N, N, false);
  const PT = new Float64Array(Rr.length);
  const M = N >> 1;
  for (let k = 0; k < N; k++) {
    for (let R = 0; R < M; R++) {
      for (let c = 0; c < N; c++) {
        const g = (r) => fine[(k * N + ((r + N) % N)) * N + c];
        PT[(k * M + R) * N + c] = 0.5 * g(2 * R) + 0.25 * g(2 * R - 1) + 0.25 * g(2 * R + 1);
      }
    }
  }
  let maxDiff = 0;
  let where = -1;
  for (let i = 0; i < Rr.length; i++) {
    const d = Math.abs(Rr[i] - PT[i]);
    if (d > maxDiff) {
      maxDiff = d;
      where = i;
    }
  }
  return { N, maxDiff, where, Rr0: Rr[where], PT0: PT[where] };
}

// Bounds-checked diagnostic for the y-only chain: wraps arrays in a Proxy that
// throws on out-of-range reads (typed arrays silently return undefined).
export function runExpROOB({ N = 8 } = {}) {
  const chain = makeGalerkinChain([N, N, N], 1e-3, 1, 1, false);
  const checked = (arr, name) =>
    new Proxy(arr, {
      get(t, p) {
        if (typeof p === "string" && /^[0-9]+$/.test(p)) {
          const i = Number(p);
          if (i >= t.length) throw new Error(`${name}: out-of-bounds read at ${i} (length ${t.length})`);
        }
        return t[p];
      },
    });
  const M = chain.dims[1];
  const n = M[0] * M[1] * M[2];
  const u = checked(new Float64Array(n), "level-1 input");
  try {
    chain.apply(1, u);
  } catch (e) {
    return { caught: e.message };
  }
  return { caught: null };
}

// Wrap the internal arrays of the y-only chain to locate the out-of-bounds read.
export function runExpROOB2({ N = 8 } = {}) {
  const chain = makeGalerkinChain([N, N, N], 1e-3, 1, 1, false);
  const checked = (arr, name) =>
    new Proxy(arr, {
      get(t, p) {
        if (typeof p === "string" && /^[0-9]+$/.test(p)) {
          const i = Number(p);
          if (i >= t.length) throw new Error(`${name}: out-of-bounds read at ${i} (length ${t.length})`);
        }
        return t[p];
      },
    });
  const [Nk, Nr, Nc] = chain.dims[0];
  const nC = chain.dims[1][0] * chain.dims[1][1] * chain.dims[1][2];
  const u = new Float64Array(nC);
  try {
    const P = checked(prolongYZ(u, Nk, Nr, Nc, false), "prolongYZ output");
    const AP = checked(applyADims(P, Nk, Nr, Nc, new Float64Array(P.length), 1e-3, 1, 1), "applyADims output");
    restrictYZ(AP, Nk, Nr, Nc, false);
  } catch (e) {
    return { caught: e.message };
  }
  return { caught: null };
}

// Direct inspection of chain.apply(1, zeros): length and first entries.
export function runExpRApplyProbe({ N = 8 } = {}) {
  const chain = makeGalerkinChain([N, N, N], 1e-3, 1, 1, false);
  const M = chain.dims[1];
  const n = M[0] * M[1] * M[2];
  const u = new Float64Array(n);
  const Au = chain.apply(1, u);
  return {
    dims0: chain.dims[0],
    dims1: chain.dims[1],
    uLength: n,
    auLength: Au.length,
    first: Array.from(Au.slice(0, 4)),
    finite: Array.from(Au.slice(0, 4)).map((v) => Number.isFinite(v)),
  };
}

// Galerkin coarse space for the 3D variable-coefficient operator, with the
// exact Galerkin diagonal for the point smoother (contrast with the
// rediscretised V-cycle used elsewhere).
export function runExpRGalerkinVC({ N = 16, tol = 1e-8, maxIter = 60, nu = 2, smoother = "point", cycle = "V" } = {}) {
  const aFn = (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
  const base = faceFields3(N, aFn);
  const cases = [
    { name: "smooth a (isotropic)", az: 1 },
    { name: "smooth a, strong x", az: 1e-2 },
  ];
  const rows = [];
  for (const kase of cases) {
    const ax = base.ax;
    const ay = base.ay;
    const az = Float64Array.from(base.az, (v) => v * kase.az);
    const uStar = exactSolution3(N);
    const f = applyA3Var(uStar, N, new Float64Array(N * N * N), ax, ay, az);
    const levels = Math.log2(N);
    const apply = (level, u) => {
      if (level === 0) return applyA3Var(u, N, new Float64Array(u.length), ax, ay, az);
      const fine = N >> (level - 1);
      const P = prolong3(u, fine);
      const AP = apply(level - 1, P);
      return restrict3(AP, fine);
    };
    const diags = [];
    for (let level = 0; level <= levels - 2; level++) {
      const M = N >> level;
      const n = M * M * M;
      const dg = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const e = new Float64Array(n);
        e[i] = 1;
        dg[i] = apply(level, e)[i];
      }
      let mx = 0;
      for (const v of dg) mx = Math.max(mx, Math.abs(v));
      for (let i = 0; i < dg.length; i++) dg[i] = Math.max(Math.abs(dg[i]), 1e-8 * mx);
      diags.push(dg);
    }
    // Exact x-line rows of the Galerkin operator (diagonal and off-diagonals).
    const rowsX = [];
    for (let level = 0; level <= levels - 2; level++) {
      const M = N >> level;
      const n = M * M * M;
      const lower = new Float64Array(n);
      const dgR = new Float64Array(n);
      const upper = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const e = new Float64Array(n);
        e[i] = 1;
        const Ae = apply(level, e);
        const c = i % M;
        dgR[i] = Ae[i];
        lower[i] = Ae[(i - c) + ((c - 1 + M) % M)];
        upper[i] = Ae[(i - c) + ((c + 1) % M)];
      }
      rowsX.push({ lower, diag: dgR, upper });
    }
    const lineSweep = (u, ff, level) => {
      const M = N >> level;
      const { lower, diag: dgR, upper } = rowsX[level];
      const Au = apply(level, u);
      const lowerRow = new Float64Array(M);
      const dgRow = new Float64Array(M);
      const upperRow = new Float64Array(M);
      const rhs = new Float64Array(M);
      for (let k = 0; k < M; k++) {
        for (let r = 0; r < M; r++) {
          for (let c = 0; c < M; c++) {
            const i = (k * M + r) * M + c;
            const cm = (c - 1 + M) % M;
            const cp = (c + 1) % M;
            lowerRow[c] = lower[i];
            dgRow[c] = dgR[i];
            upperRow[c] = upper[i];
            rhs[c] = ff[i] - Au[i] + lower[i] * u[(k * M + r) * M + cm] + dgR[i] * u[i] + upper[i] * u[(k * M + r) * M + cp];
          }
          const x = solveCyclicTridiagonal(lowerRow, dgRow, upperRow, rhs);
          for (let c = 0; c < M; c++) u[(k * M + r) * M + c] = x[c];
        }
      }
    };
    const vc = (u, ff, level) => {
      const M = N >> level;
      const n = M * M * M;
      const dg = diags[level];
      if (M <= 4 || (cycle === "two-grid" && level >= 1)) {
        // Exact (CG to machine precision) solve on this level.
        const r = Float64Array.from(ff);
        const p = Float64Array.from(r);
        let rr = 0;
        for (const v of r) rr += v * v;
        for (let q = 0; q < 4 * n && rr > 1e-30; q++) {
          const Ap = apply(level, p);
          let pAp = 0;
          for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
          const al = rr / pAp;
          for (let i = 0; i < n; i++) {
            u[i] += al * p[i];
            r[i] -= al * Ap[i];
          }
          let rn = 0;
          for (const v of r) rn += v * v;
          const be = rn / rr;
          rr = rn;
          for (let i = 0; i < n; i++) p[i] = r[i] + be * p[i];
        }
        return;
      }
      for (let q = 0; q < nu; q++) {
        if (smoother === "line-x") {
          lineSweep(u, ff, level);
        } else {
          const Au = apply(level, u);
          for (let i = 0; i < n; i++) u[i] += (2 / 3) * ((ff[i] - Au[i]) / dg[i]);
        }
      }
      const Au = apply(level, u);
      const r = new Float64Array(u.length);
      for (let i = 0; i < r.length; i++) r[i] = ff[i] - Au[i];
      const rc = restrict3(r, M);
      const ec = new Float64Array(rc.length);
      vc(ec, rc, level + 1);
      const e = prolong3(ec, M);
      for (let i = 0; i < u.length; i++) u[i] += e[i];
      for (let q = 0; q < nu; q++) {
        if (smoother === "line-x") {
          lineSweep(u, ff, level);
        } else {
          const Au2 = apply(level, u);
          for (let i = 0; i < n; i++) u[i] += (2 / 3) * ((ff[i] - Au2[i]) / dg[i]);
        }
      }
    };
    const u = new Float64Array(N * N * N);
    let done = false;
    for (let it = 1; it <= maxIter && !done; it++) {
      vc(u, f, 0);
      const r = applyA3Var(u, N, new Float64Array(u.length), ax, ay, az);
      let rn = 0;
      let fn = 0;
      for (let i = 0; i < r.length; i++) {
        rn += (f[i] - r[i]) ** 2;
        fn += f[i] * f[i];
      }
      const res = Math.sqrt(rn / fn);
      if (res < tol) {
        rows.push({ case: kase.name, iterations: it, converged: true, finalResidual: res });
        done = true;
      } else if (it === maxIter) {
        rows.push({ case: kase.name, iterations: it, converged: false, finalResidual: res });
      }
    }
  }
  return { N, rows };
}

// x-only semicoarsening (the strong direction is x here), Galerkin coarse
// space with the exact diagonal, point smoother. This mirrors the verified y,z
// semicoarsening but coarsens along x.
export function restrictX(r, Nk, Nr, Nc) {
  const Mc = Nc >> 1;
  const rc = new Float64Array(Nk * Nr * Mc);
  for (let k = 0; k < Nk; k++) {
    for (let rr = 0; rr < Nr; rr++) {
      for (let C = 0; C < Mc; C++) {
        const c0 = 2 * C;
        const base = (k * Nr + rr) * Nc;
        rc[(k * Nr + rr) * Mc + C] = (r[base + ((c0 - 1 + Nc) % Nc)] + 2 * r[base + c0] + r[base + ((c0 + 1) % Nc)]) / 4;
      }
    }
  }
  return rc;
}
export function prolongX(ec, Nk, Nr, Nc) {
  const Mc = Nc >> 1;
  const u = new Float64Array(Nk * Nr * Nc);
  for (let k = 0; k < Nk; k++) {
    for (let rr = 0; rr < Nr; rr++) {
      for (let c = 0; c < Nc; c++) {
        const cf = c / 2;
        const c0 = Math.floor(cf);
        const tc = cf - c0;
        u[(k * Nr + rr) * Nc + c] = (1 - tc) * ec[(k * Nr + rr) * Mc + (c0 % Mc)] + tc * ec[(k * Nr + rr) * Mc + ((c0 + 1) % Mc)];
      }
    }
  }
  return u;
}

export function runExpRSemiVCX({ N = 16, tol = 1e-8, maxIter = 60, nu = 2, strong = "x", cheapDiag = false, exactClosedDiag = false, symmetryCheck = false } = {}) {
  const aFn = (x, y, z) => 1 + 0.8 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
  const base = faceFields3(N, aFn);
  const ax0 = strong === "x" ? base.ax : Float64Array.from(base.ax, (v) => v * 1e-2);
  const ay0 = strong === "x" ? Float64Array.from(base.ay, (v) => v * 1e-2) : base.ay;
  const az0 = strong === "x" ? Float64Array.from(base.az, (v) => v * 1e-2) : base.az;
  const uStar = exactSolution3(N);
  const f = applyA3Var(uStar, N, new Float64Array(N * N * N), ax0, ay0, az0);

  const levels = [];
  {
    let axL = ax0;
    let ayL = ay0;
    let azL = az0;
    let nk = N;
    let nr = N;
    let nc = N;
    for (;;) {
      levels.push({ Nk: nk, Nr: nr, Nc: nc, ax: axL, ay: ayL, az: azL });
      if (nc <= 4) break;
      const M = nc >> 1;
      const axc = new Float64Array(nk * nr * M);
      const ayc = new Float64Array(nk * nr * M);
      const azc = new Float64Array(nk * nr * M);
      for (let k = 0; k < nk; k++) {
        for (let r = 0; r < nr; r++) {
          for (let C = 0; C < M; C++) {
            const i = (k * nr + r) * nc + C;
            const iF = (k * nr + r) * nc + C; // placeholder
            axc[(k * nr + r) * M + C] = 0.25 * (axL[(k * nr + r) * nc + 2 * C] + axL[(k * nr + r) * nc + 2 * C + 1] + axL[(k * nr + r) * nc + ((2 * C - 1 + nc) % nc)] + axL[(k * nr + r) * nc + ((2 * C + 2) % nc)]);
            ayc[(k * nr + r) * M + C] = 0.5 * (ayL[(k * nr + r) * nc + 2 * C] + ayL[(k * nr + r) * nc + 2 * C + 1]);
            azc[(k * nr + r) * M + C] = 0.5 * (azL[(k * nr + r) * nc + 2 * C] + azL[(k * nr + r) * nc + 2 * C + 1]);
          }
        }
      }
      axL = axc;
      ayL = ayc;
      azL = azc;
      nc = M;
    }
  }

  const apply = (level, u) => {
    if (level === 0) return applyA3Var(u, N, new Float64Array(u.length), ax0, ay0, az0);
    const L = levels[level - 1];
    const P = prolongX(u, L.Nk, L.Nr, L.Nc);
    const AP = apply(level - 1, P);
    return restrictX(AP, L.Nk, L.Nr, L.Nc);
  };

  const dgFull = exactClosedDiag ? exactHaarDiagonal3(N, ax0, ay0, az0) : null;
  const diags = levels.map((L, l) => {
    const n = L.Nk * L.Nr * L.Nc;
    let dg;
    if (exactClosedDiag) {
      // Exact Haar diagonal in closed form (O(N^3) once), sliced per level.
      dg = new Float64Array(n);
      for (let k = 0; k < L.Nk; k++) for (let r = 0; r < L.Nr; r++) for (let c = 0; c < L.Nc; c++) dg[(k * L.Nr + r) * L.Nc + c] = dgFull[(k * N + r) * N + c];
    } else if (cheapDiag) {
      // Face-sum diagonal of the level operator: cheap and positive.
      dg = new Float64Array(n);
      for (let k = 0; k < L.Nk; k++) {
        for (let r = 0; r < L.Nr; r++) {
          for (let c = 0; c < L.Nc; c++) {
            const i = (k * L.Nr + r) * L.Nc + c;
            dg[i] =
              L.ax[i] + L.ax[(k * L.Nr + r) * L.Nc + ((c - 1 + L.Nc) % L.Nc)] +
              L.ay[i] + L.ay[(k * L.Nr + ((r - 1 + L.Nr) % L.Nr)) * L.Nc + c] +
              L.az[i] + L.az[(((k - 1 + L.Nk) % L.Nk) * L.Nr + r) * L.Nc + c];
          }
        }
      }
    } else {
      dg = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const e = new Float64Array(n);
        e[i] = 1;
        dg[i] = apply(l, e)[i];
      }
    }
    let mx = 0;
    for (const v of dg) mx = Math.max(mx, Math.abs(v));
    for (let i = 0; i < n; i++) dg[i] = Math.max(Math.abs(dg[i]), 1e-8 * mx);
    return dg;
  });

  const u = new Float64Array(N * N * N);
  const vc = (uu, ff, level) => {
    const L = levels[level];
    const n = L.Nk * L.Nr * L.Nc;
    const dg = diags[level];
    if (L.Nc <= 4) {
      for (let q = 0; q < 60; q++) {
        const Au = apply(level, uu);
        for (let i = 0; i < n; i++) uu[i] += (2 / 3) * ((ff[i] - Au[i]) / dg[i]);
      }
      return;
    }
    for (let q = 0; q < nu; q++) {
      const Au = apply(level, uu);
      for (let i = 0; i < n; i++) uu[i] += (2 / 3) * ((ff[i] - Au[i]) / dg[i]);
    }
    const Au = apply(level, uu);
    const r = new Float64Array(uu.length);
    for (let i = 0; i < r.length; i++) r[i] = ff[i] - Au[i];
    const rc = restrictX(r, L.Nk, L.Nr, L.Nc);
    const ec = new Float64Array(rc.length);
    vc(ec, rc, level + 1);
    // Remove any nullspace (constant) component added by the coarse solve, so
    // the preconditioner stays A-self-adjoint on the quotient space.
    let em = 0;
    for (const v of ec) em += v;
    em /= ec.length;
    for (let i = 0; i < ec.length; i++) ec[i] -= em;
    const e = prolongX(ec, L.Nk, L.Nr, L.Nc);
    for (let i = 0; i < uu.length; i++) uu[i] += e[i];
    for (let q = 0; q < nu; q++) {
      const Au2 = apply(level, uu);
      for (let i = 0; i < n; i++) uu[i] += (2 / 3) * ((ff[i] - Au2[i]) / dg[i]);
    }
  };
  if (symmetryCheck) {
    // A-self-adjointness: <V u, A v> must equal <A u, V v>.
    let sd = 7;
    const rand = () => {
      sd = (sd * 1103515245 + 12345) & 0x7fffffff;
      return sd / 0x7fffffff - 0.5;
    };
    const uu = Float64Array.from({ length: N * N * N }, rand);
    const vv = Float64Array.from({ length: N * N * N }, rand);
    // Compare on the range of A (mean-zero) since A is singular.
    const projMean = (a) => {
      let m = 0;
      for (const v of a) m += v;
      m /= a.length;
      for (let i = 0; i < a.length; i++) a[i] -= m;
    };
    projMean(uu);
    projMean(vv);
    const Vu = new Float64Array(N * N * N);
    vc(Vu, uu, 0);
    const Vv = new Float64Array(N * N * N);
    vc(Vv, vv, 0);
    const Av = applyA3Var(vv, N, new Float64Array(vv.length), ax0, ay0, az0);
    const Au = applyA3Var(uu, N, new Float64Array(uu.length), ax0, ay0, az0);
    let lhs = 0;
    let rhs = 0;
    for (let i = 0; i < uu.length; i++) {
      lhs += Vu[i] * Av[i];
      rhs += Au[i] * Vv[i];
    }
    return { N, symmetry: { lhs, rhs, ratio: lhs / rhs } };
  }

  let mgResult = null;
  for (let it = 1; it <= maxIter; it++) {
    vc(u, f, 0);
    const r = applyA3Var(u, N, new Float64Array(u.length), ax0, ay0, az0);
    let rn = 0;
    let fn = 0;
    for (let i = 0; i < r.length; i++) {
      rn += (f[i] - r[i]) ** 2;
      fn += f[i] * f[i];
    }
    const res = Math.sqrt(rn / fn);
    if (res < tol) {
      mgResult = { iterations: it, converged: true, finalResidual: res };
      break;
    }
    if (it === maxIter) mgResult = { iterations: it, converged: false, finalResidual: res };
  }

  // CG versus PCG with the x-semicoarsening V-cycle as preconditioner.
  const solveCG = (usePrecond) => {
    const n = N * N * N;
    const x = new Float64Array(n);
    const r = Float64Array.from(f);
    const mkZ = () => {
      if (!usePrecond) return Float64Array.from(r);
      const t = new Float64Array(n);
      vc(t, r, 0);
      return t;
    };
    const z = mkZ();
    const p = Float64Array.from(z);
    let rz = 0;
    for (let i = 0; i < n; i++) rz += r[i] * z[i];
    let nf = 0;
    for (const v of f) nf += v * v;
    nf = Math.sqrt(nf);
    for (let it = 1; it <= 200; it++) {
      const Ap = apply(0, p);
      let pAp = 0;
      for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
      const al = rz / pAp;
      for (let i = 0; i < n; i++) {
        x[i] += al * p[i];
        r[i] -= al * Ap[i];
      }
      let rn = 0;
      for (const v of r) rn += v * v;
      rn = Math.sqrt(rn);
      if (rn / nf < tol) return { iterations: it, converged: true, finalResidual: rn / nf };
      const zNew = mkZ();
      let rzN = 0;
      for (let i = 0; i < n; i++) rzN += r[i] * zNew[i];
      const be = rzN / rz;
      rz = rzN;
      for (let i = 0; i < n; i++) p[i] = zNew[i] + be * p[i];
    }
    let rn = 0;
    for (const v of r) rn += v * v;
    return { iterations: 200, converged: false, finalResidual: Math.sqrt(rn) / nf };
  };

  // Top-level fields keep the earlier report table working.
  return { N, strong, iterations: mgResult.iterations, converged: mgResult.converged, finalResidual: mgResult.finalResidual, mg: mgResult, cg: solveCG(false), pcg: solveCG(true) };
}

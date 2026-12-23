// Experiment T -- 2D semicoarsening cross-check against provable-skips #20.
//
// Setup reproduced from that note: periodic 64x64,
//   A = -(1/h^2)(d_xx + r d_yy), r = 4 (y is the strong direction),
// Galerkin coarse operators, nu = 1 + 1 smoothing with omega = 2/3,
// coarsest level solved to high accuracy.
//
// Their reported V-cycle spectral radii:
//   full coarsening, point Jacobi      1.1320 (diverges)
//   full coarsening, y-line           0.2194
//   semicoarsening y, point          13.18  (diverges)
//   semicoarsening y, y-line         95.03  (diverges)
//
// Here we estimate rho by power iteration on our own V-cycle for the same
// four configurations and compare.

import { solveCyclicTridiagonal, eigenSym, eigenGeneral } from "../src/linalg.mjs";
import { mulberry32 } from "../src/rng.mjs";

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
const norm = (a) => Math.sqrt(dot(a, a));
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

// Layout [y][x]: index = y * Nx + x.
function applyA2(u, Nx, Ny, out, ratio) {
  for (let y = 0; y < Ny; y++) {
    const ym = ((y - 1 + Ny) % Ny) * Nx;
    const yp = ((y + 1) % Ny) * Nx;
    const y0 = y * Nx;
    for (let x = 0; x < Nx; x++) {
      const xm = (x - 1 + Nx) % Nx;
      const xp = (x + 1) % Nx;
      out[y0 + x] =
        (2 + 2 * ratio) * u[y0 + x] -
        u[y0 + xm] -
        u[y0 + xp] -
        ratio * u[ym + x] -
        ratio * u[yp + x];
    }
  }
  return out;
}

function restrict2(r, Nx, Ny) {
  const Mx = Nx >> 1;
  const My = Ny >> 1;
  const rc = new Float64Array(My * Mx);
  const g = (y, x) => r[(((y % Ny) + Ny) % Ny) * Nx + (((x % Nx) + Nx) % Nx)];
  for (let Y = 0; Y < My; Y++) {
    for (let X = 0; X < Mx; X++) {
      let s = 0;
      for (let dy = 0; dy < 3; dy++) {
        for (let dx = 0; dx < 3; dx++) {
          s += [1, 2, 1][dy] * [1, 2, 1][dx] * g(2 * Y - 1 + dy, 2 * X - 1 + dx);
        }
      }
      rc[Y * Mx + X] = s / 16;
    }
  }
  return rc;
}

function prolong2(ec, Nx, Ny) {
  const Mx = Nx >> 1;
  const My = Ny >> 1;
  const u = new Float64Array(Nx * Ny);
  for (let y = 0; y < Ny; y++) {
    const fy = y / 2;
    const y0 = Math.floor(fy);
    const ty = fy - y0;
    for (let x = 0; x < Nx; x++) {
      const fx = x / 2;
      const x0 = Math.floor(fx);
      const tx = fx - x0;
      let s = 0;
      for (let dy = 0; dy < 2; dy++) {
        const wy = dy ? ty : 1 - ty;
        for (let dx = 0; dx < 2; dx++) {
          const wx = dx ? tx : 1 - tx;
          s += wy * wx * ec[((y0 + dy) % My) * Mx + ((x0 + dx) % Mx)];
        }
      }
      u[y * Nx + x] = s;
    }
  }
  return u;
}

function restrictY(r, Nx, Ny) {
  const My = Ny >> 1;
  const rc = new Float64Array(My * Nx);
  for (let Y = 0; Y < My; Y++) {
    for (let x = 0; x < Nx; x++) {
      const ym = ((2 * Y - 1) % Ny + Ny) % Ny;
      const y0 = 2 * Y;
      const yp = (2 * Y + 1) % Ny;
      rc[Y * Nx + x] = (r[ym * Nx + x] + 2 * r[y0 * Nx + x] + r[yp * Nx + x]) / 4;
    }
  }
  return rc;
}

function prolongY(ec, Nx, Ny) {
  const My = Ny >> 1;
  const u = new Float64Array(Nx * Ny);
  for (let y = 0; y < Ny; y++) {
    const fy = y / 2;
    const y0 = Math.floor(fy);
    const ty = fy - y0;
    for (let x = 0; x < Nx; x++) {
      u[y * Nx + x] = (1 - ty) * ec[(y0 % My) * Nx + x] + ty * ec[((y0 + 1) % My) * Nx + x];
    }
  }
  return u;
}

// provable-skips transfer pair: FW with decimation, and zero-insertion plus
// 2 * [1 2 1] / 4 interpolation.
function restrictYPS(r, Nx, Ny) {
  const My = Ny >> 1;
  const rc = new Float64Array(My * Nx);
  for (let Y = 0; Y < My; Y++) {
    for (let x = 0; x < Nx; x++) {
      const ym = ((2 * Y - 1) % Ny + Ny) % Ny;
      const y0 = 2 * Y;
      const yp = (2 * Y + 1) % Ny;
      rc[Y * Nx + x] = (r[ym * Nx + x] + 2 * r[y0 * Nx + x] + r[yp * Nx + x]) / 4;
    }
  }
  return rc;
}

function prolongYPS(ec, Nx, Ny) {
  const My = Ny >> 1;
  const w = new Float64Array(Ny * Nx);
  for (let Y = 0; Y < My; Y++) for (let x = 0; x < Nx; x++) w[(2 * Y) * Nx + x] = ec[Y * Nx + x];
  const u = new Float64Array(Ny * Nx);
  for (let y = 0; y < Ny; y++) {
    for (let x = 0; x < Nx; x++) {
      u[y * Nx + x] = 2 * (w[((y - 1 + Ny) % Ny) * Nx + x] + 2 * w[y * Nx + x] + w[((y + 1) % Ny) * Nx + x]) / 4;
    }
  }
  return u;
}

function makeChain(Nx, Ny, ratio, mode, transfer = "standard") {
  const dims = [];
  let nx = Nx;
  let ny = Ny;
  for (;;) {
    dims.push([nx, ny]);
    if (ny <= 4) break;
    ny >>= 1;
    if (mode === "both") nx >>= 1;
  }
  const apply = (level, u) => {
    if (level === 0) return applyA2(u, dims[0][0], dims[0][1], new Float64Array(u.length), ratio);
    const [fx, fy] = dims[level - 1];
    const P = mode === "both" ? prolong2(u, fx, fy) : transfer === "ps" ? prolongYPS(u, fx, fy) : prolongY(u, fx, fy);
    const AP = apply(level - 1, P);
    return mode === "both" ? restrict2(AP, fx, fy) : transfer === "ps" ? restrictYPS(AP, fx, fy) : restrictY(AP, fx, fy);
  };
  return { dims, apply, ratio };
}

function solveDense(Ain, b) {
  const n = b.length;
  const A = Ain.map((row) => Float64Array.from(row));
  const x = Float64Array.from(b);
  for (let k = 0; k < n; k++) {
    let piv = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > Math.abs(A[piv][k])) piv = i;
    if (piv !== k) {
      [A[k], A[piv]] = [A[piv], A[k]];
      const t = x[k];
      x[k] = x[piv];
      x[piv] = t;
    }
    const akk = A[k][k];
    for (let i = k + 1; i < n; i++) {
      const factor = A[i][k] / akk;
      if (factor === 0) continue;
      for (let j = k; j < n; j++) A[i][j] -= factor * A[k][j];
      x[i] -= factor * x[k];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j];
    x[i] = s / A[i][i];
  }
  return x;
}

function solveCoarsestExact(level, chain, f) {
  const n = f.length;
  const A = [];
  for (let j = 0; j < n; j++) {
    const e = new Float64Array(n);
    e[j] = 1;
    A.push(chain.apply(level, e));
  }
  return solveDense(A, f);
}

function solveCoarsest(level, chain, f) {
  const n = f.length;
  const u = new Float64Array(n);
  const r = Float64Array.from(f);
  const p = Float64Array.from(f);
  let rr = dot(r, r);
  for (let k = 0; k < 300; k++) {
    const Ap = chain.apply(level, p);
    const pAp = dot(p, Ap);
    if (Math.abs(pAp) < 1e-300) break;
    const al = rr / pAp;
    for (let i = 0; i < n; i++) {
      u[i] += al * p[i];
      r[i] -= al * Ap[i];
    }
    const rn = dot(r, r);
    const be = rn / rr;
    rr = rn;
    for (let i = 0; i < n; i++) p[i] = r[i] + be * p[i];
  }
  return u;
}

// Radix-2 complex FFT (in place) and a 2D wrapper on a [Ny][Nx] layout.
function fft1(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k];
        const ui = im[i + k];
        const j = i + k + len / 2;
        const vr = re[j] * cr - im[j] * ci;
        const vi = re[j] * ci + im[j] * cr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[j] = ur - vr;
        im[j] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

function fft2(re, im, Nx, Ny, inverse) {
  const rowR = new Float64Array(Nx);
  const rowI = new Float64Array(Nx);
  for (let y = 0; y < Ny; y++) {
    for (let x = 0; x < Nx; x++) {
      rowR[x] = re[y * Nx + x];
      rowI[x] = im[y * Nx + x];
    }
    fft1(rowR, rowI, inverse);
    for (let x = 0; x < Nx; x++) {
      re[y * Nx + x] = rowR[x];
      im[y * Nx + x] = rowI[x];
    }
  }
  const colR = new Float64Array(Ny);
  const colI = new Float64Array(Ny);
  for (let x = 0; x < Nx; x++) {
    for (let y = 0; y < Ny; y++) {
      colR[y] = re[y * Nx + x];
      colI[y] = im[y * Nx + x];
    }
    fft1(colR, colI, inverse);
    for (let y = 0; y < Ny; y++) {
      re[y * Nx + x] = colR[y];
      im[y * Nx + x] = colI[y];
    }
  }
}

function smooth(u, f, level, chain, nu, smoother, omega = 2 / 3) {
  const [Nx, Ny] = chain.dims[level];
  const diag = 2 + 2 * chain.ratio;
  const ratio = chain.ratio;
  if (smoother === "symbol-line-fft") {
    // provable-skips check.py exactly: in Fourier space
    //   v <- S v + w b,  S = 1 - omega*lam/lamB,  w = omega/(4 lamB)
    // with lam = sx + r sy and lamB = r sy + 0.5 (unscaled units).
    const ur = new Float64Array(u.length);
    const ui = new Float64Array(u.length);
    const br = new Float64Array(f.length);
    const bi = new Float64Array(f.length);
    for (let it = 0; it < nu; it++) {
      ur.set(u);
      ui.fill(0);
      br.set(f);
      bi.fill(0);
      fft2(ur, ui, Nx, Ny, false);
      fft2(br, bi, Nx, Ny, false);
      for (let y = 0; y < Ny; y++) {
        const sy = Math.sin((Math.PI * y) / Ny) ** 2;
        for (let x = 0; x < Nx; x++) {
          const sx = Math.sin((Math.PI * x) / Nx) ** 2;
          const lamB = ratio * sy + 0.5;
          const S = 1 - (omega * (sx + ratio * sy)) / lamB;
          const W = -omega / (4 * lamB); // w = omega/lamB with lamB < 0
          const i = y * Nx + x;
          ur[i] = S * ur[i] + W * br[i];
          ui[i] = S * ui[i] + W * bi[i];
        }
      }
      fft2(ur, ui, Nx, Ny, true);
      u.set(ur);
    }
    return;
  }
  if (smoother === "symbol-line") {
    // provable-skips check.py line smoother (homogeneous form, b = 0):
    //   S = 1 - omega * lam / lamB, v <- S v
    // with lam the symbol of A and lamB the symbol of the y-line operator
    //   L_B = (2r + 2) I - r (shift_y + shift_y^-1).
    // In physical space: solve L_B z = (L_B - omega A) v per column.
    for (let it = 0; it < nu; it++) {
      // Their lambda is the *rediscretized* symbol at each level, not the
      // Galerkin operator.
      const Av = applyA2(u, Nx, Ny, new Float64Array(u.length), ratio);
      const q = new Float64Array(u.length);
      for (let y = 0; y < Ny; y++) {
        for (let x = 0; x < Nx; x++) {
          const i = y * Nx + x;
          const ym = ((y - 1 + Ny) % Ny) * Nx + x;
          const yp = ((y + 1) % Ny) * Nx + x;
          q[i] = (2 * ratio + 2) * u[i] - ratio * u[ym] - ratio * u[yp] - omega * Av[i] + omega * f[i];
        }
      }
      const lower = new Float64Array(Ny);
      const diagRow = new Float64Array(Ny);
      const upper = new Float64Array(Ny);
      const rhs = new Float64Array(Ny);
      for (let x = 0; x < Nx; x++) {
        for (let y = 0; y < Ny; y++) {
          lower[y] = -ratio;
          diagRow[y] = 2 * ratio + 2;
          upper[y] = -ratio;
          rhs[y] = q[y * Nx + x];
        }
        const z = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
        for (let y = 0; y < Ny; y++) u[y * Nx + x] = z[y];
      }
    }
    return;
  }
  if (smoother === "symbol-point") {
    // provable-skips check.py: S = 1 - omega(sx + sy), w = omega h^2/4,
    // v <- S v - w b  (in our unscaled units: S v = (1+omega) v - (omega/4) sum_nb
    // and w b = (omega/4) b). The b term has the opposite sign of Richardson.
    for (let it = 0; it < nu; it++) {
      const v = new Float64Array(u.length);
      for (let y = 0; y < Ny; y++) {
        for (let x = 0; x < Nx; x++) {
          const i = y * Nx + x;
          const nb =
            u[y * Nx + ((x - 1 + Nx) % Nx)] +
            u[y * Nx + ((x + 1) % Nx)] +
            u[((y - 1 + Ny) % Ny) * Nx + x] +
            u[((y + 1) % Ny) * Nx + x];
          v[i] = (1 + omega) * u[i] - (omega / 4) * nb - (omega / 4) * f[i];
        }
      }
      u.set(v);
    }
    return;
  }
  if (smoother === "line-y") {
    const lower = new Float64Array(Ny);
    const diagRow = new Float64Array(Ny);
    const upper = new Float64Array(Ny);
    const rhs = new Float64Array(Ny);
    for (let it = 0; it < nu; it++) {
      for (let x = 0; x < Nx; x++) {
        for (let y = 0; y < Ny; y++) {
          lower[y] = -ratio;
          diagRow[y] = diag;
          upper[y] = -ratio;
          rhs[y] =
            f[y * Nx + x] +
            u[y * Nx + ((x - 1 + Nx) % Nx)] +
            u[y * Nx + ((x + 1) % Nx)];
        }
        const col = solveCyclicTridiagonal(lower, diagRow, upper, rhs);
        for (let y = 0; y < Ny; y++) u[y * Nx + x] = col[y];
      }
    }
    return;
  }
  for (let it = 0; it < nu; it++) {
    const Au = chain.apply(level, u);
    for (let i = 0; i < u.length; i++) u[i] += omega * ((f[i] - Au[i]) / diag);
  }
}

function vcycle(u, f, level, chain, opts) {
  const [, Ny] = chain.dims[level];
  if (Ny <= 4) {
    const sol = opts.coarsest === "cg" ? solveCoarsest(level, chain, f) : solveCoarsestExact(level, chain, f);
    for (let i = 0; i < u.length; i++) u[i] += sol[i];
    return;
  }
  smooth(u, f, level, chain, opts.nu1, opts.smoother);
  const Au = chain.apply(level, u);
  const r = new Float64Array(u.length);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - Au[i];
  const [Nx, Nyf] = chain.dims[level];
  const rc = opts.mode === "both" ? restrict2(r, Nx, Nyf) : restrictY(r, Nx, Nyf);
  const ec = new Float64Array(rc.length);
  vcycle(ec, rc, level + 1, chain, opts);
  const [Nxc, Nyc] = chain.dims[level];
  const e = opts.mode === "both" ? prolong2(ec, Nxc, Nyc) : prolongY(ec, Nxc, Nyc);
  for (let i = 0; i < u.length; i++) u[i] += e[i];
  smooth(u, f, level, chain, opts.nu2, opts.smoother);
}

function relResidual(u, f, chain) {
  const Au = chain.apply(0, u);
  const r = new Float64Array(u.length);
  for (let i = 0; i < r.length; i++) r[i] = f[i] - Au[i];
  return norm(r) / norm(f);
}

export function runExpT({ N = 64, ratio = 4, cycles = 200, omega = 2 / 3, transfer = "standard" } = {}) {
  const rng = mulberry32(12345);
  const raw = Float64Array.from({ length: N * N }, () => rng());
  const m = mean(raw);
  const u0 = Float64Array.from(raw, (v) => v - m);
  // Homogeneous error-propagation protocol (as in provable-skips): the
  // V-cycle is applied to the error with zero right-hand side and rho is the
  // growth factor of ||u||. This is the operator whose spectral radius the
  // other repo reports; the smoother definitions differ, so the protocol must
  // match for the numbers to be comparable.
  const f = new Float64Array(N * N);

  const rows = [];
  for (const mode of ["both", "y"]) {
    for (const smoother of ["point", "line-y", "symbol-point", "symbol-line", "symbol-line-fft"]) {
      const chain = makeChain(N, N, ratio, mode, transfer);
      const u = Float64Array.from(u0);
      const history = [];
      const opts = { nu1: 1, nu2: 1, smoother, mode, omega };
      for (let cyc = 1; cyc <= cycles; cyc++) {
        vcycle(u, f, 0, chain, opts);
        // provable-skips removes the constant nullspace component before
        // measuring the growth factor.
        const mu = mean(u);
        for (let i = 0; i < u.length; i++) u[i] -= mu;
        const nv = norm(u);
        history.push(nv);
        // Power iteration: normalise so rho > 1 does not overflow.
        if (nv > 0) for (let i = 0; i < u.length; i++) u[i] /= nv;
      }
      // provable-skips averages the per-cycle growth factors of the last 20
      // power iterations.
      // Average the growth factors of the last 20 iterations, but stop the
      // window at the last iteration whose norm is above the round-off floor.
      let end = history.length - 1;
      while (end > 0 && history[end] < 1e-12) end--;
      const window = history.slice(Math.max(0, end - 19), end + 1);
      const rho = window.length > 0 ? mean(window) : history[history.length - 1];
      rows.push({ mode, smoother, rho, finalResidual: history[history.length - 1], history });
    }
  }
  return { N, ratio, cycles, rows };
}

// Exact spectral radius of the 2D V-cycle on the mean-zero subspace. The
// V-cycle operator V is built explicitly (one column per unit vector), the
// mean-zero subspace is represented by an orthonormal basis Q, and
// V' = Q^T V Q is symmetrised in the A inner product:
//   W = A'^{1/2} V' A'^{-1/2}  (symmetric),  rho = max |eig(W)|.
const matMul = (X, Y) => {
  const n = X.length;
  const k = Y.length;
  const m = Y[0].length;
  const Z = Array.from({ length: n }, () => new Float64Array(m));
  for (let i = 0; i < n; i++) {
    for (let l = 0; l < k; l++) {
      const x = X[i][l];
      if (x === 0) continue;
      for (let j = 0; j < m; j++) Z[i][j] += x * Y[l][j];
    }
  }
  return Z;
};
const matFromEig = (vals, vecs) => {
  const n = vals.length;
  const M = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) M[a][b] += vals[i] * vecs[a][i] * vecs[b][i];
    }
  }
  return M;
};

export function runExpTExact({ N = 8, mode = "both", smoother = "point", ratio = 4 } = {}) {
  const chain = makeChain(N, N, ratio, mode);
  const n = N * N;
  // Dense A and V (columns = images of unit vectors).
  const A = Array.from({ length: n }, () => new Float64Array(n));
  const V = Array.from({ length: n }, () => new Float64Array(n));
  for (let j = 0; j < n; j++) {
    const e = new Float64Array(n);
    e[j] = 1;
    const Ae = applyA2(e, N, N, new Float64Array(n), ratio);
    const u = Float64Array.from(e);
    vcycle(u, new Float64Array(n), 0, chain, { nu1: 1, nu2: 1, smoother, mode, omega: 2 / 3 });
    for (let i = 0; i < n; i++) {
      A[i][j] = Ae[i];
      V[i][j] = u[i];
    }
  }
  // Orthonormal mean-zero basis Q (n x (n-1)): Helmert basis.
  const Q = Array.from({ length: n }, () => new Float64Array(n - 1));
  for (let j = 0; j < n - 1; j++) {
    const norm = Math.sqrt((j + 1) * (j + 2));
    for (let i = 0; i <= j; i++) Q[i][j] = 1 / norm;
    Q[j + 1][j] = -(j + 1) / norm;
  }
  const Qt = Array.from({ length: n - 1 }, (_, j) => Float64Array.from({ length: n }, (_, i) => Q[i][j]));
  const Ap = matMul(matMul(Qt, A), Q);
  const Vp = matMul(matMul(Qt, V), Q);
  const { values: av, vectors: Avec } = eigenSym(Ap);
  const half = matFromEig(av.map((v) => Math.sqrt(Math.max(v, 1e-30))), Avec);
  const invHalf = matFromEig(av.map((v) => 1 / Math.sqrt(Math.max(v, 1e-30))), Avec);
  const W = matMul(matMul(half, Vp), invHalf);
  const Ws = W.map((row, i) => row.map((x, j) => 0.5 * (x + W[j][i])));
  const { values: wv } = eigenSym(Ws);
  const rhoExact = Math.max(...wv.map(Math.abs));
  let asym = 0;
  for (let i = 0; i < W.length; i++) for (let j = 0; j < W.length; j++) asym = Math.max(asym, Math.abs(W[i][j] - W[j][i]));
  const { re, im } = eigenGeneral(Vp);
  const rhoTrue = Math.max(...re.map((v, i) => Math.hypot(v, im[i])));
  return { N, mode, smoother, rhoTrue, rhoSymmetrized: rhoExact, asymmetry: asym };
}

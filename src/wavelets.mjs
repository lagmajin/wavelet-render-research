// Orthogonal wavelet filter banks and separable 2D transforms.
// Boundary handling is periodic (the domain is treated as a torus [0,1)^2).
// Everything is plain Float64Array math: no dependencies.

export const HAAR = {
  name: "haar",
  h: [Math.SQRT1_2, Math.SQRT1_2],
};

const S3 = Math.sqrt(3);
export const D4 = {
  name: "d4",
  // Daubechies-2 (4 taps), orthonormal scaling filter.
  h: [
    (1 + S3) / (4 * Math.SQRT2),
    (3 + S3) / (4 * Math.SQRT2),
    (3 - S3) / (4 * Math.SQRT2),
    (1 - S3) / (4 * Math.SQRT2),
  ],
};

// Quadrature-mirror high-pass: g[k] = (-1)^k h[L-1-k].
const highPassCache = new Map();
function cachedHighPass(h) {
  const key = h.join(",");
  const cached = highPassCache.get(key);
  if (cached) return cached;
  const L = h.length;
  const g = new Array(L);
  for (let k = 0; k < L; k++) g[k] = (k % 2 === 0 ? 1 : -1) * h[L - 1 - k];
  highPassCache.set(key, g);
  return g;
}

// Public accessor: returns a fresh copy so callers cannot corrupt the cache
// (issue #5). Internal users read the cached array directly.
export function highPass(h) {
  return Array.from(cachedHighPass(h));
}

// One analysis step on a periodic 1D signal of even length.
// Optional aOut/dOut reuse caller buffers (same arithmetic, no allocation).
export function dwt1(x, h, aOut = null, dOut = null) {
  const N = x.length;
  const L = h.length;
  const g = cachedHighPass(h);
  const half = N >> 1;
  const a = aOut ?? new Float64Array(half);
  const d = dOut ?? new Float64Array(half);
  for (let n = 0; n < half; n++) {
    let sa = 0;
    let sd = 0;
    let idx = 2 * n;
    for (let k = 0; k < L; k++) {
      const xi = x[idx];
      sa += h[k] * xi;
      sd += g[k] * xi;
      idx++;
      if (idx === N) idx = 0;
    }
    a[n] = sa;
    d[n] = sd;
  }
  return { a, d };
}

// One synthesis step. For an orthonormal bank this is the exact inverse
// (and equals the adjoint of dwt1 with periodic extension).
export function idwt1(a, d, h, xOut = null) {
  const half = a.length;
  const N = half << 1;
  const L = h.length;
  const g = cachedHighPass(h);
  let x;
  if (xOut) {
    x = xOut;
    x.fill(0);
  } else {
    x = new Float64Array(N);
  }
  for (let n = 0; n < half; n++) {
    const an = a[n];
    const dn = d[n];
    let m = 2 * n;
    for (let k = 0; k < L; k++) {
      x[m] += h[k] * an + g[k] * dn;
      m++;
      if (m === N) m = 0;
    }
  }
  return x;
}

// In-place separable 2D forward transform of an N x N image (row-major).
// After `levels` steps the layout is the standard dyadic one:
// LL in the top-left block, details in the three remaining quadrants per level.
export function dwt2(img, N, levels, h) {
  const out = Float64Array.from(img);
  const tmp = new Float64Array(N);
  const aBuf = new Float64Array(N >> 1);
  const dBuf = new Float64Array(N >> 1);
  for (let lev = 0; lev < levels; lev++) {
    const M = N >> lev;
    const half = M >> 1;
    const a = aBuf.subarray(0, half);
    const d = dBuf.subarray(0, half);
    // Rows.
    for (let r = 0; r < M; r++) {
      const off = r * N;
      for (let c = 0; c < M; c++) tmp[c] = out[off + c];
      dwt1(tmp.subarray(0, M), h, a, d);
      for (let c = 0; c < half; c++) {
        out[off + c] = a[c];
        out[off + half + c] = d[c];
      }
    }
    // Columns.
    for (let c = 0; c < M; c++) {
      for (let r = 0; r < M; r++) tmp[r] = out[r * N + c];
      dwt1(tmp.subarray(0, M), h, a, d);
      for (let r = 0; r < half; r++) {
        out[r * N + c] = a[r];
        out[(half + r) * N + c] = d[r];
      }
    }
  }
  return out;
}

// Inverse of dwt2.
export function idwt2(coefs, N, levels, h) {
  const out = Float64Array.from(coefs);
  const tmp = new Float64Array(N);
  const xBuf = new Float64Array(N);
  for (let lev = levels - 1; lev >= 0; lev--) {
    const M = N >> lev;
    const half = M >> 1;
    // Columns.
    for (let c = 0; c < M; c++) {
      for (let r = 0; r < M; r++) tmp[r] = out[r * N + c];
      const x = idwt1(tmp.subarray(0, half), tmp.subarray(half, M), h, xBuf.subarray(0, M));
      for (let r = 0; r < M; r++) out[r * N + c] = x[r];
    }
    // Rows.
    for (let r = 0; r < M; r++) {
      const off = r * N;
      for (let c = 0; c < M; c++) tmp[c] = out[off + c];
      const x = idwt1(tmp.subarray(0, half), tmp.subarray(half, M), h, xBuf.subarray(0, M));
      for (let c = 0; c < M; c++) out[off + c] = x[c];
    }
  }
  return out;
}

// Indices of the approximation block at the coarsest level (size K x K).
export function approxMask(N, levels) {
  const K = N >> levels;
  const mask = new Uint8Array(N * N);
  for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) mask[r * N + c] = 1;
  return mask;
}

// Detail coefficients ranked by decreasing magnitude (approximation excluded).
export function rankDetails(coefs, N, levels) {
  const mask = approxMask(N, levels);
  const cand = [];
  for (let i = 0; i < coefs.length; i++) {
    if (!mask[i] && coefs[i] !== 0) cand.push({ i, v: Math.abs(coefs[i]) });
  }
  cand.sort((p, q) => q.v - p.v);
  return cand;
}

// Rebuild coefficients keeping the approximation block plus the `keep`
// largest ranked details.
export function composeKept(coefs, N, levels, ranked, keep) {
  const mask = approxMask(N, levels);
  const out = new Float64Array(N * N);
  for (let i = 0; i < out.length; i++) if (mask[i]) out[i] = coefs[i];
  const k = Math.min(keep, ranked.length);
  for (let j = 0; j < k; j++) out[ranked[j].i] = coefs[ranked[j].i];
  return out;
}

// Convenience wrapper: hard-threshold to the `keep` largest details.
export function keepLargest(coefs, N, levels, keep) {
  return composeKept(coefs, N, levels, rankDetails(coefs, N, levels), keep);
}

// Squared L2 norm (Parseval: the orthonormal transform preserves energy).
export function l2sq(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return s;
}

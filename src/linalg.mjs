// Dense linear algebra helpers (zero dependencies).

// Classical Jacobi eigensolver for symmetric matrices given as rows.
// Returns eigenvalues and eigenvectors: vectors[k][i] is the k-th component
// of the i-th eigenvector.
export function eigenSym(Ain) {
  const n = Ain.length;
  const A = Ain.map((row) => Float64Array.from(row));
  const V = Array.from({ length: n }, (_, i) => {
    const v = new Float64Array(n);
    v[i] = 1;
    return v;
  });

  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-28) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-18) continue;
        const app = A[p][p];
        const aqq = A[q][q];
        const theta = (aqq - app) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }

  return { values: Array.from({ length: n }, (_, i) => A[i][i]), vectors: V };
}

// Solve a cyclic tridiagonal system (periodic wrap) via a Thomas factorization
// of the non-cyclic part plus a 2x2 Woodbury correction.
export function solveCyclicTridiagonal(lower, diag, upper, rhs) {
  const n = rhs.length;
  const m = new Float64Array(n);
  const cp = new Float64Array(n);
  m[0] = diag[0];
  cp[0] = upper[0] / m[0];
  for (let i = 1; i < n; i++) {
    m[i] = diag[i] - lower[i] * cp[i - 1];
    cp[i] = i < n - 1 ? upper[i] / m[i] : 0;
  }
  const solve0 = (b) => {
    const d = new Float64Array(n);
    d[0] = b[0] / m[0];
    for (let i = 1; i < n; i++) d[i] = (b[i] - lower[i] * d[i - 1]) / m[i];
    const x = new Float64Array(n);
    x[n - 1] = d[n - 1];
    for (let i = n - 2; i >= 0; i--) x[i] = d[i] - cp[i] * x[i + 1];
    return x;
  };
  const e0 = new Float64Array(n);
  e0[0] = 1;
  const en = new Float64Array(n);
  en[n - 1] = 1;
  const y = solve0(rhs);
  const z1 = solve0(e0);
  const z2 = solve0(en);
  const alpha = lower[0];
  const beta = upper[n - 1];
  const a11 = 1 + alpha * z1[n - 1];
  const a12 = beta * z2[n - 1];
  const a21 = alpha * z1[0];
  const a22 = 1 + beta * z2[0];
  const det = a11 * a22 - a12 * a21;
  const b1 = y[n - 1];
  const b2 = y[0];
  const w1 = (b1 * a22 - a12 * b2) / det;
  const w2 = (a11 * b2 - b1 * a21) / det;
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = y[i] - w1 * alpha * z1[i] - w2 * beta * z2[i];
  return x;
}



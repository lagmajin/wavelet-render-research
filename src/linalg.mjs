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



// Hessenberg reduction by Householder reflections.
export function hessenberg(Ain) {
  const n = Ain.length;
  const H = Ain.map((r) => Float64Array.from(r));
  for (let k = 0; k < n - 2; k++) {
    const len = n - k - 1;
    const v = new Float64Array(len);
    for (let i = 0; i < len; i++) v[i] = H[k + 1 + i][k];
    let nrm = 0;
    for (const t of v) nrm += t * t;
    nrm = Math.sqrt(nrm);
    if (nrm < 1e-300) continue;
    const alpha = v[0] >= 0 ? -nrm : nrm;
    v[0] -= alpha;
    let vv = 0;
    for (const t of v) vv += t * t;
    if (vv < 1e-300) continue;
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let i = 0; i < len; i++) s += v[i] * H[k + 1 + i][j];
      const fac = (2 * s) / vv;
      for (let i = 0; i < len; i++) H[k + 1 + i][j] -= fac * v[i];
    }
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < len; j++) s += H[i][k + 1 + j] * v[j];
      const fac = (2 * s) / vv;
      for (let j = 0; j < len; j++) H[i][k + 1 + j] -= fac * v[j];
    }
  }
  return H;
}

// General real eigenvalues by the shifted QR algorithm with deflation.
// Each QR step is an explicit Householder QR of the active Hessenberg block,
// which keeps the eigenvalue invariants unambiguous.
export function eigenGeneral(Ain, { maxIter = 5000, tol = 1e-13 } = {}) {
  const H = hessenberg(Ain);
  const n = H.length;
  const re = [];
  const im = [];
  let m = n - 1;
  let iter = 0;
  while (m >= 0 && iter < maxIter) {
    let l = m;
    while (l > 0) {
      const scale = Math.abs(H[l - 1][l - 1]) + Math.abs(H[l][l]);
      if (Math.abs(H[l][l - 1]) <= tol * (scale + 1e-300)) {
        H[l][l - 1] = 0;
        break;
      }
      l--;
    }
    if (l === m) {
      re.push(H[m][m]);
      im.push(0);
      m--;
      continue;
    }
    if (l === m - 1) {
      const a = H[m - 1][m - 1];
      const b = H[m - 1][m];
      const c = H[m][m - 1];
      const d = H[m][m];
      const tr = a + d;
      const det = a * d - b * c;
      const disc = tr * tr - 4 * det;
      if (disc >= 0) {
        re.push((tr + Math.sqrt(disc)) / 2, (tr - Math.sqrt(disc)) / 2);
        im.push(0, 0);
      } else {
        re.push(tr / 2, tr / 2);
        im.push(Math.sqrt(-disc) / 2, -Math.sqrt(-disc) / 2);
      }
      m -= 2;
      continue;
    }
    iter++;
    // Wilkinson shift from the trailing 2x2 of the active block.
    const a = H[m - 1][m - 1];
    const b = H[m - 1][m];
    const c = H[m][m - 1];
    const d = H[m][m];
    const tr = a + d;
    const det = a * d - b * c;
    const disc = tr * tr - 4 * det;
    let mu;
    if (disc >= 0) {
      const l1 = (tr + Math.sqrt(disc)) / 2;
      const l2 = (tr - Math.sqrt(disc)) / 2;
      mu = Math.abs(l1 - d) < Math.abs(l2 - d) ? l1 : l2;
    } else {
      mu = d;
    }
    const size = m - l + 1;
    const R = Array.from({ length: size }, (_, i) => Float64Array.from({ length: size }, (_, j) => H[l + i][l + j] - (i === j ? mu : 0)));
    const Q = Array.from({ length: size }, (_, i) => {
      const q = new Float64Array(size);
      q[i] = 1;
      return q;
    });
    for (let k = 0; k < size - 1; k++) {
      const v = new Float64Array(size - k);
      for (let i = k; i < size; i++) v[i - k] = R[i][k];
      let nrm = 0;
      for (const t of v) nrm += t * t;
      nrm = Math.sqrt(nrm);
      if (nrm < 1e-300) continue;
      const alpha = v[0] >= 0 ? -nrm : nrm;
      v[0] -= alpha;
      let vv = 0;
      for (const t of v) vv += t * t;
      if (vv < 1e-300) continue;
      for (let j = k; j < size; j++) {
        let s = 0;
        for (let i = k; i < size; i++) s += v[i - k] * R[i][j];
        const fac = (2 * s) / vv;
        for (let i = k; i < size; i++) R[i][j] -= fac * v[i - k];
      }
      for (let i = 0; i < size; i++) {
        let s = 0;
        for (let j = k; j < size; j++) s += Q[i][j] * v[j - k];
        const fac = (2 * s) / vv;
        for (let j = k; j < size; j++) Q[i][j] -= fac * v[j - k];
      }
    }
    for (let i = 0; i < size; i++) {
      for (let j = 0; j < size; j++) {
        let s = 0;
        for (let k2 = 0; k2 < size; k2++) s += R[i][k2] * Q[k2][j];
        H[l + i][l + j] = s + (i === j ? mu : 0);
      }
    }
  }
  return { re, im, iterations: iter };
}

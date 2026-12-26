// Spectral helpers for experiment X ( Issue #21 ): CIE 1931 2-degree
// colour-matching functions, XYZ / xyY, CIELAB and CIEDE2000.
//
// CMF knots are the published 10 nm table for 380..730 nm
// (x-bar / y-bar / z-bar rows). Values between knots are linearly
// interpolated onto the working wavelength grid; no extrapolation
// beyond 730 nm is attempted (LED phosphor emission there is negligible
// for the comparisons here, and the CMF tails are ~1e-3 of peak).

export const CMF_WAVELENGTHS = Array.from({ length: 36 }, (_, i) => 380 + 10 * i);
const XBAR = [0.001368,0.004243,0.01431,0.04351,0.13438,0.2839,0.34828,0.3362,0.2908,0.19536,0.09564,0.03201,0.0049,0.0093,0.06327,0.1655,0.2904,0.43345,0.5945,0.7621,0.9163,1.0263,1.0622,1.0026,0.85445,0.6424,0.4479,0.2835,0.1649,0.0874,0.04677,0.0227,0.011359,0.00579,0.002899,0.00144];
const YBAR = [0.000039,0.00012,0.000396,0.00121,0.004,0.0116,0.023,0.038,0.06,0.09098,0.13902,0.20802,0.323,0.503,0.71,0.862,0.954,0.99495,0.995,0.952,0.87,0.757,0.631,0.503,0.381,0.265,0.175,0.107,0.061,0.032,0.017,0.00821,0.004102,0.002091,0.001047,0.00052];
const ZBAR = [0.00645,0.02005,0.06785,0.2074,0.6456,1.3856,1.74706,1.77211,1.6692,1.28764,0.81295,0.46518,0.272,0.1582,0.07825,0.04216,0.0203,0.00875,0.0039,0.0021,0.00165,0.0011,0.0008,0.00034,0.00019,0.00005,0.00002,0,0,0,0,0,0,0,0,0];

function interpKnots(table, lam) {
  if (lam <= 380) return table[0];
  if (lam >= 730) return table[table.length - 1];
  const t = (lam - 380) / 10;
  const i = Math.floor(t);
  const f = t - i;
  return table[i] * (1 - f) + table[i + 1] * f;
}

export function cmfAt(lam) {
  return [interpKnots(XBAR, lam), interpKnots(YBAR, lam), interpKnots(ZBAR, lam)];
}

// Uniform wavelength grid (nm). N must be a power of two for the Haar work.
export function wavelengthGrid(N = 128, lo = 380, hi = 730) {
  const step = (hi - lo) / (N - 1);
  return Array.from({ length: N }, (_, i) => lo + i * step);
}

export function cmfGrid(waves) {
  const x = new Float64Array(waves.length), y = new Float64Array(waves.length), z = new Float64Array(waves.length);
  waves.forEach((w, i) => { const [a, b, c] = cmfAt(w); x[i] = a; y[i] = b; z[i] = c; });
  return { x, y, z };
}

// XYZ of spectrum S (optionally times reflectance R), trapezoidal-ish sum
// with the grid spacing. Scale is arbitrary but consistent across calls.
export function xyzOf(S, cmf, step, R = null) {
  let X = 0, Y = 0, Z = 0;
  for (let i = 0; i < S.length; i++) {
    const w = R ? S[i] * R[i] : S[i];
    X += w * cmf.x[i]; Y += w * cmf.y[i]; Z += w * cmf.z[i];
  }
  return [X * step, Y * step, Z * step];
}

export function xyYOf(XYZ) {
  const [X, Y, Z] = XYZ;
  const s = X + Y + Z;
  return s > 0 ? [X / s, Y / s, Y] : [0, 0, Y];
}

// CIELAB with a given reference white (Xn, Yn, Zn), Yn typically 1 or 100.
export function labOf(XYZ, white) {
  const f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : ((24389 / 27) * t + 16) / 116);
  const fx = f(XYZ[0] / white[0]), fy = f(XYZ[1] / white[1]), fz = f(XYZ[2] / white[2]);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

// CIEDE2000 between two Lab colours.
export function deltaE00(l1, l2) {
  const [L1, a1, b1] = l1, [L2, a2, b2] = l2;
  const C1 = Math.hypot(a1, b1), C2 = Math.hypot(a2, b2);
  const Cbar = (C1 + C2) / 2;
  const G = 0.5 * (1 - Math.sqrt(Cbar ** 7 / (Cbar ** 7 + 25 ** 7)));
  const ap1 = (1 + G) * a1, ap2 = (1 + G) * a2;
  const Cp1 = Math.hypot(ap1, b1), Cp2 = Math.hypot(ap2, b2);
  const hp = (ap, b) => {
    if (ap === 0 && b === 0) return 0;
    const h = Math.atan2(b, ap);
    return h < 0 ? h + 2 * Math.PI : h;
  };
  const hp1 = hp(ap1, b1), hp2 = hp(ap2, b2);
  const dLp = L2 - L1, dCp = Cp2 - Cp1;
  let dhp = 0;
  if (Cp1 * Cp2 !== 0) {
    dhp = hp2 - hp1;
    if (dhp > Math.PI) dhp -= 2 * Math.PI;
    else if (dhp < -Math.PI) dhp += 2 * Math.PI;
  }
  const dHp = 2 * Math.sqrt(Cp1 * Cp2) * Math.sin(dhp / 2);
  const Lbarp = (L1 + L2) / 2, Cbarp = (Cp1 + Cp2) / 2;
  let hbarp;
  if (Cp1 * Cp2 === 0) hbarp = hp1 + hp2;
  else if (Math.abs(hp1 - hp2) <= Math.PI) hbarp = (hp1 + hp2) / 2;
  else if (hp1 + hp2 < 2 * Math.PI) hbarp = (hp1 + hp2 + 2 * Math.PI) / 2;
  else hbarp = (hp1 + hp2 - 2 * Math.PI) / 2;
  const T = 1 - 0.17 * Math.cos(hbarp - Math.PI / 6) + 0.24 * Math.cos(2 * hbarp) + 0.32 * Math.cos(3 * hbarp + Math.PI / 30) - 0.20 * Math.cos(4 * hbarp - 7 * Math.PI / 18);
  const dTheta = (Math.PI / 6) * Math.exp(-(((hbarp * 180 / Math.PI - 275) / 25) ** 2));
  const Rc = 2 * Math.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25 ** 7));
  const Sl = 1 + (0.015 * (Lbarp - 50) ** 2) / Math.sqrt(20 + (Lbarp - 50) ** 2);
  const Sc = 1 + 0.045 * Cbarp;
  const Sh = 1 + 0.015 * Cbarp * T;
  const Rt = -Math.sin(2 * dTheta) * Rc;
  return Math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh));
}

// Numeric Jacobian of Lab w.r.t. XYZ at a point (for contribution scores).
export function labJacobian(XYZ, white) {
  const J = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let j = 0; j < 3; j++) {
    const h = Math.max(Math.abs(XYZ[j]) * 1e-6, 1e-9);
    const up = [...XYZ]; up[j] += h;
    const dn = [...XYZ]; dn[j] -= h;
    const lp = labOf(up, white), ln = labOf(dn, white);
    for (let i = 0; i < 3; i++) J[i][j] = (lp[i] - ln[i]) / (2 * h);
  }
  return J;
}

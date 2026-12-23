// Synthetic radiance fields on the torus [0,1)^2.
// They stand in for rendered images / radiance signals with different
// regularity: smooth, edge-dominated, and pure discontinuity.

const TAU = 2 * Math.PI;

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

// Smooth, band-limited-ish illumination: no discontinuities.
export function smoothField(x, y) {
  let v = 0.10;
  v += 0.55 * Math.exp(-((x - 0.30) ** 2 + (y - 0.34) ** 2) / (2 * 0.07 * 0.07));
  v += 0.38 * Math.exp(-((x - 0.72) ** 2 + (y - 0.62) ** 2) / (2 * 0.05 * 0.05));
  v += 0.22 * Math.exp(-((x - 0.52) ** 2 + (y - 0.18) ** 2) / (2 * 0.10 * 0.10));
  v += 0.10 * Math.sin(TAU * x) * Math.cos(TAU * y);
  return clamp01(v);
}

// A "scene": smooth illumination, a wavy shadow edge, a textured sphere with
// a sharp silhouette, a glossy ring and a thin bright line. This mixes C^inf
// regions with jump discontinuities along curves, like real rendered images.
export function sceneField(x, y) {
  let v = 0.14 + 0.30 * Math.exp(-(((x - 0.30) ** 2 + (y - 0.30) ** 2)) / 0.06);

  // Sharp wavy occluder edge (step discontinuity).
  if (y > 0.56 + 0.06 * Math.sin(TAU * (2 * x + 0.15))) v += 0.22;

  // Textured sphere with a sharp silhouette.
  const dx = x - 0.63;
  const dy = y - 0.47;
  const r = Math.hypot(dx, dy);
  if (r < 0.19) {
    const checker = (Math.floor(x / 0.05) + Math.floor(y / 0.05)) & 1;
    v = checker ? 0.86 : 0.34;
    v *= 0.75 + 0.25 * Math.sqrt(Math.max(0, 1 - (r / 0.19) ** 2));
  }

  // Glossy ring around the sphere (sharp but continuous).
  v += 0.25 * Math.exp(-((r - 0.205) ** 2) / 0.0006);

  // Thin bright line (high frequency, continuous).
  const line = Math.abs(y - (0.18 + 0.04 * Math.sin(TAU * 3 * x)));
  v += 0.18 * Math.exp(-(line ** 2) / 0.00008);

  return clamp01(v);
}

// Worst case for isotropic wavelets: discontinuities everywhere. Rotated and
// with a non-dyadic period so it is not accidentally aligned with the grid.
export function checkerField(x, y) {
  const ca = Math.cos(0.4);
  const sa = Math.sin(0.4);
  const u = x * ca + y * sa;
  const v = -x * sa + y * ca;
  const c = (Math.floor(u / 0.09) + Math.floor(v / 0.09)) & 1;
  return c ? 0.9 : 0.15;
}

export const FIELDS = {
  scene: {
    fn: sceneField,
    label: "scene (edges + texture)",
    regularity: "piecewise smooth with jump curves",
  },
  smooth: {
    fn: smoothField,
    label: "smooth (Gaussian mixture)",
    regularity: "C^infinity",
  },
  checker: {
    fn: checkerField,
    label: "checkerboard",
    regularity: "jump discontinuities everywhere",
  },
};

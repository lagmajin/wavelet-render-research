// Synthetic 3D radiance fields on [0,1)^3.
// They stand in for volumetric / rendered 3D signals with different regularity.

const TAU = 2 * Math.PI;

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

// Smooth Gaussian mixture plus a low-frequency sinusoidal term.
export function smooth3D(x, y, z) {
  let v = 0.12;
  v += 0.50 * Math.exp(-(((x - 0.30) ** 2 + (y - 0.38) ** 2 + (z - 0.48) ** 2)) / (2 * 0.08 * 0.08));
  v += 0.30 * Math.exp(-(((x - 0.70) ** 2 + (y - 0.66) ** 2 + (z - 0.30) ** 2)) / (2 * 0.06 * 0.06));
  v += 0.16 * Math.exp(-(((x - 0.48) ** 2 + (y - 0.20) ** 2 + (z - 0.72) ** 2)) / (2 * 0.10 * 0.10));
  v += 0.08 * Math.sin(TAU * x) * Math.cos(TAU * y) * Math.sin(TAU * z);
  return clamp01(v);
}

// Textured sphere with a sharp silhouette, a glossy shell, a wavy plane step,
// and a smooth background. Mixes C^inf regions with jump surfaces, like a
// rendered volumetric / multi-layer scene.
export function scene3D(x, y, z) {
  let v = 0.12 + 0.25 * Math.exp(-(((x - 0.30) ** 2 + (y - 0.35) ** 2 + (z - 0.40) ** 2)) / 0.08);

  // Wavy occluding plane (step discontinuity).
  if (y > 0.55 + 0.05 * Math.sin(TAU * (2 * x + z))) v += 0.18;

  // Textured sphere with a sharp silhouette.
  const dx = x - 0.62;
  const dy = y - 0.48;
  const dz = z - 0.42;
  const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (r < 0.20) {
    const checker = (Math.floor(x / 0.045) + Math.floor(y / 0.045) + Math.floor(z / 0.045)) & 1;
    v = checker ? 0.82 : 0.30;
    v *= 0.75 + 0.25 * Math.sqrt(Math.max(0, 1 - (r / 0.20) ** 2));
  }

  // Glossy shell around the sphere (sharp but continuous).
  v += 0.20 * Math.exp(-((r - 0.215) ** 2) / 0.0008);

  return clamp01(v);
}

// Worst case for isotropic wavelets: discontinuities on oblique planes with a
// non-dyadic cell size, so they are not accidentally aligned with the grid.
export function checker3D(x, y, z) {
  const ca = Math.cos(0.4);
  const sa = Math.sin(0.4);
  const u = x * ca + y * sa;
  const v = -x * sa + y * ca;
  const w = 0.9 * z + 0.1 * x - 0.1 * y;
  const c = (Math.floor(u / 0.09) + Math.floor(v / 0.09) + Math.floor(w / 0.09)) & 1;
  return c ? 0.90 : 0.15;
}

export const FIELDS3D = {
  scene: {
    fn: scene3D,
    label: "3D scene (sphere + plane step)",
    regularity: "piecewise smooth with jump surfaces",
  },
  smooth: {
    fn: smooth3D,
    label: "3D smooth (Gaussian mixture)",
    regularity: "C^infinity",
  },
  checker: {
    fn: checker3D,
    label: "3D checkerboard",
    regularity: "jump discontinuities everywhere",
  },
};
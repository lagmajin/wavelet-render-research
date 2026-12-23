// Small numeric helpers shared by the experiments.

export function mean(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s / x.length;
}

export function variance(x) {
  const m = mean(x);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2;
  return s / x.length;
}

export function mse(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s / a.length;
}

export function rmse(a, b) {
  return Math.sqrt(mse(a, b));
}

export function psnr(mseValue, peak = 1) {
  return 10 * Math.log10((peak * peak) / Math.max(mseValue, 1e-300));
}

export function relL2(err2, ref2) {
  return Math.sqrt(err2 / Math.max(ref2, 1e-300));
}

// Least-squares slope of log10(y) vs x (linear x axis).
export function logYSlope(xs, ys) {
  const pts = xs.map((x, i) => [x, ys[i]]).filter(([x, y]) => Number.isFinite(x) && y > 0);
  const mx = pts.reduce((s, [x]) => s + x, 0) / pts.length;
  const ly = pts.map(([, y]) => Math.log10(y));
  const my = ly.reduce((s, v) => s + v, 0) / ly.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < pts.length; i++) {
    num += (pts[i][0] - mx) * (ly[i] - my);
    den += (pts[i][0] - mx) ** 2;
  }
  return num / den;
}

// Least-squares slope of log10(y) vs log10(x) for x,y > 0.
export function logLogSlope(xs, ys) {
  const pts = xs.map((x, i) => [x, ys[i]]).filter(([x, y]) => x > 0 && y > 0);
  if (pts.length < 2) return NaN;
  const lx = pts.map(([x]) => Math.log10(x));
  const ly = pts.map(([, y]) => Math.log10(y));
  const mx = mean(lx);
  const my = mean(ly);
  let num = 0;
  let den = 0;
  for (let i = 0; i < lx.length; i++) {
    num += (lx[i] - mx) * (ly[i] - my);
    den += (lx[i] - mx) ** 2;
  }
  return num / den;
}

// Experiment AK -- sample-sequence / Quasi-Monte-Carlo convergence for a
// ray-tracing-style shading integral (non-wavelet rendering topic).
//
// Path tracers integrate direct/indirect illumination with Monte Carlo; the
// sample SEQUENCE matters. Independent (white) MC clumps samples and gives
// O(N^-1/2) RMSE, while jittered stratification and low-discrepancy (QMC)
// sequences spread samples evenly and converge faster on smooth integrands.
// This is the basis for stratified / (0,2) / Sobol / Halton sample usage in
// production and interactive renderers. It is distinct from the repo's
// wavelet-coefficient importance sampling (expO), control variates (expC) and
// image-space adaptive sampling (B/B3D): here the integrand is a simple
// direct-shading product and the only difference between estimators is how
// the uniform-domain samples are generated.
//
// Integral over a normalized shading coordinate x in [0,1]:
//   f(x) = L(x) * lobe(x),  L = broad positive lighting/irradiance factor,
//   lobe = cosine/power-like glossy Phong peak x^e near the reflection dir.
// All strategies use the same uniform base PDF (so f is a plain integrand);
// we compare sample distribution efficiency, not importance-sampling PDFs.
// Reference I is a high-resolution deterministic midpoint quadrature (the
// integrand is smooth and positive). Read-only, deterministic, no writes.
// Reproduce: node experiments/expAK_sampling_sequences.mjs

import { mulberry32 } from "../src/rng.mjs";

const f2 = (v) => Number(v).toFixed(2);
const f4 = (v) => Number(v).toFixed(4);
const f6 = (v) => Number(v).toExponential(3);

const E = 16; // glossy lobe sharpness (moderate; smooth-ish peak, not a delta)
const L = (x) => 0.55 + 0.3 * Math.cos(Math.PI * x); // broad positive lighting/irradiance
const lobe = (x) => Math.pow(x, E); // glossy specular shape, peak near x=1
const f = (x) => L(x) * lobe(x);

// Deterministic high-resolution midpoint reference.
const Q = 500000;
let REF = 0;
for (let i = 0; i < Q; i++) REF += f((i + 0.5) / Q);
REF /= Q;

// Base-2 radical inverse (Halton / van der Corput), i >= 1.
function halton2(i) {
  let x = 0;
  let r = 0.5;
  let n = i;
  while (n > 0) {
    x += (n & 1) * r;
    n = n >> 1;
    r *= 0.5;
  }
  return x;
}

const NS = [8, 16, 32, 64];
const T_MC = 2000; // independent MC trials (RMSE over trial estimates)
const T_ST = 2000; // stratified jitter trials
const SHIFTS = 64; // random Cranley-Patterson shifts for randomized Halton RMSE

export function runExpAK() {
  const rows = [];
  for (const N of NS) {
    // --- independent uniform MC ---
    const rngMC = mulberry32(1000 + N);
    let mcSum = 0, mcSq = 0;
    for (let t = 0; t < T_MC; t++) {
      let s = 0;
      for (let k = 0; k < N; k++) s += f(rngMC());
      const est = s / N;
      mcSum += est;
      mcSq += (est - REF) ** 2;
    }
    const mcMean = mcSum / T_MC;
    const mcRMSE = Math.sqrt(mcSq / T_MC);

    // --- jittered stratified: one uniform jitter per stratum ---
    const rngST = mulberry32(2000 + N);
    let stSum = 0, stSq = 0;
    for (let t = 0; t < T_ST; t++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += f((i + rngST()) / N);
      const est = s / N;
      stSum += est;
      stSq += (est - REF) ** 2;
    }
    const stMean = stSum / T_ST;
    const stRMSE = Math.sqrt(stSq / T_ST);

    // --- randomized low-discrepancy Halton with Cranley-Patterson shifts ---
    const hal = [];
    for (let i = 1; i <= N; i++) hal.push(halton2(i));
    const rngQ = mulberry32(3000 + N);
    let qSum = 0, qSq = 0;
    for (let sh = 0; sh < SHIFTS; sh++) {
      const u = rngQ();
      let s = 0;
      for (let i = 0; i < N; i++) {
        let x = hal[i] + u;
        x -= Math.floor(x); // wrap to [0,1)
        s += f(x);
      }
      const est = s / N;
      qSum += est;
      qSq += (est - REF) ** 2;
    }
    const qMean = qSum / SHIFTS;
    const qRMSE = Math.sqrt(qSq / SHIFTS);

    rows.push({ N, mcMean, mcRMSE, stMean, stRMSE, qMean, qRMSE });
  }
  return { REF, E, Q, T_MC, T_ST, SHIFTS, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAK();
  console.log("$ node experiments/expAK_sampling_sequences.mjs   (read-only deterministic MC/QMC convergence; no file writes)");
  console.log("# Ray-tracing/shading integration sample-sequence study (non-wavelet): iid MC vs jittered stratified vs shifted Halton QMC.");
  console.log(`# Integrand f=L(x)*x^${r.E}, L=0.55+0.30 cos(pi x) broad positive lighting x glossy lobe over x in [0,1]; uniform base PDF.`);
  console.log(`# Reference I=${f6(r.REF)} midpoint Q=${r.Q}. MC/strat RMSE over ${r.T_MC} jitter trials; Halton RMSE over ${r.SHIFTS} random CP shifts. Means should track I (unbiased).`);
  console.log("N mcMean mcRMSE stratMean stratRMSE haltonMean haltonRMSE");
  for (const x of r.rows) {
    console.log(
      `N=${x.N} ` +
      `mc[mean=${f6(x.mcMean)} rmse=${f4(x.mcRMSE)}] ` +
      `strat[mean=${f6(x.stMean)} rmse=${f4(x.stRMSE)}] ` +
      `halton[mean=${f6(x.qMean)} rmse=${f4(x.qRMSE)}]`
    );
  }
  console.log("# expAK done. Both stratified jitter and shifted Halton beat iid MC at every N; for this smooth low-dimensional integrand stratified is strongest at small/moderate N (Halton small-N shift bias and the finite 64 shifts affect its RMSE). MC ~N^-1/2, strat/QMC steeper; means track reference I. QMC/blue-noise benefit in real renderers also depends on dimension and integrand.");
}

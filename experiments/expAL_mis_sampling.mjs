// Experiment AL -- Multiple Importance Sampling (MIS) for direct-lighting-style
// Monte Carlo integration: broad/hemisphere sampling vs glossy-lobe sampling,
// combined with the Veach balance and power heuristics.
//
// Non-wavelet ray-tracing / light-transport topic. The repo covers wavelet
// coefficient importance sampling (expO), control variates (expC) and image
// adaptive sampling (B/B3D), but not the canonical light-vs-BRDF MIS choice a
// path tracer makes for direct illumination. This is a flat-domain, exact-PDF
// two-strategy Veach-style variance testbed (no real ray tracer / area-light
// visibility / hemisphere measure; those are the parked specular/ray-tracer
// thread). The principle and estimator weights are the standard ones.
//
// Integral over a normalized shading coordinate x in [0,1]:
//   f(x) = broad(x) + A * lobe(x)
//   broad = 0.55 + 0.30 cos(pi x)   (smooth ambient/irradiance/hemisphere-like)
//   lobe  = x^e                     (sharp glossy Phong/cosine-power peak near 1)
// Two exact normalized candidate sampling strategies:
//   p_U(x) = 1                      uniform / broad-hemisphere / ambient strategy
//   p_P(x) = (e+1) x^e              glossy BRDF/lobe importance strategy,
//                                    inverse CDF Y = U^(1/(e+1)).
// Both PDFs are valid and positive on (0,1], so every estimator is unbiased in
// expectation; finite-sample RMSE differs strongly because each strategy
// under-samples the other factor's high-variance region. Read-only,
// deterministic mulberry32 streams, no file writes. Self-prints.
// Reproduce: node experiments/expAL_mis_sampling.mjs

import { mulberry32 } from "../src/rng.mjs";

const f3 = (v) => Number(v).toFixed(3);
const f4 = (v) => Number(v).toFixed(4);
const f6 = (v) => Number(v).toExponential(3);

const E = 40; // glossy lobe sharpness
const A = 6; // lobe peak amplitude
const N = 32; // total samples per trial (m from each strategy for MIS)
const M = N / 2;
const T = 8000; // independent trials per estimator

const broad = (x) => 0.55 + 0.3 * Math.cos(Math.PI * x);
const lobe = (x) => Math.pow(x, E);
const f = (x) => broad(x) + A * lobe(x);
const pP = (x) => (E + 1) * Math.pow(x, E); // normalized lobe PDF; CDF = x^(E+1)

// Deterministic high-res midpoint quadrature reference + analytic check.
const Q = 200000;
let refQuad = 0;
for (let i = 0; i < Q; i++) refQuad += f((i + 0.5) / Q);
refQuad /= Q;
const refAnalytic = 0.55 + A / (E + 1); // ∫broad = 0.55 (cos term integrates to 0), ∫A x^E = A/(E+1)

function rmseAndMean(estimates, ref) {
  let sum = 0, sq = 0;
  for (const e of estimates) {
    sum += e;
    sq += (e - ref) ** 2;
  }
  const mean = sum / estimates.length;
  const rmse = Math.sqrt(sq / estimates.length);
  return { mean, rmse };
}

export function runExpAL() {
  // Independent streams per estimator so each is self-contained; equal N/T.
  const rngU = mulberry32(4100 + N);
  const rngP = mulberry32(5100 + N);
  const rngMIS = mulberry32(6100 + N);

  const estU = [];
  const estP = [];
  const estBal = [];
  const estPow = [];

  for (let t = 0; t < T; t++) {
    // Uniform-only: N iid U[0,1], F = mean f(X) (p_U = 1).
    let su = 0;
    for (let k = 0; k < N; k++) su += f(rngU());
    estU.push(su / N);

    // Lobe/BRDF-only: N iid Y ~ p_P via inverse CDF, F = mean f(Y)/p_P(Y).
    let sp = 0;
    for (let k = 0; k < N; k++) {
      const u = rngP();
      const y = Math.pow(u, 1 / (E + 1));
      sp += f(y) / pP(y);
    }
    estP.push(sp / N);

    // MIS multi-sample model: m uniform + m lobe samples, total N=2m.
    const U = [];
    const Y = [];
    for (let k = 0; k < M; k++) {
      U.push(rngMIS());
      Y.push(Math.pow(rngMIS(), 1 / (E + 1)));
    }
    const nU = M, nP = M;
    let fBal = 0, fPow = 0;
    // uniform-strategy samples
    for (const x of U) {
      const pu = 1;
      const pp = pP(x);
      const den = nU * pu + nP * pp;
      const wBal = (nU * pu) / den;
      const wPow = (nU * pu) ** 2 / ((nU * pu) ** 2 + (nP * pp) ** 2);
      fBal += (1 / nU) * wBal * f(x) / pu;
      fPow += (1 / nU) * wPow * f(x) / pu;
    }
    // lobe-strategy samples
    for (const y of Y) {
      const pu = 1;
      const pp = pP(y);
      const den = nU * pu + nP * pp;
      const wBal = (nP * pp) / den;
      const wPow = (nP * pp) ** 2 / ((nU * pu) ** 2 + (nP * pp) ** 2);
      fBal += (1 / nP) * wBal * f(y) / pp;
      fPow += (1 / nP) * wPow * f(y) / pp;
    }
    estBal.push(fBal);
    estPow.push(fPow);
  }

  const ref = refQuad; // quadrature is the reported reference
  return {
    E, A, N, M, T, Q, refQuad, refAnalytic,
    uniform: rmseAndMean(estU, ref),
    lobe: rmseAndMean(estP, ref),
    misBalance: rmseAndMean(estBal, ref),
    misPower: rmseAndMean(estPow, ref),
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAL();
  console.log("$ node experiments/expAL_mis_sampling.mjs   (read-only deterministic MIS/variance test; no file writes)");
  console.log("# Direct-lighting-style product f=broad ambient/irradiance + A*glossy lobe x^E over x in [0,1]; uniform p=1 vs lobe p=(E+1)x^E.");
  console.log(`# E=${r.E} A=${r.A} total samples N=${r.N} (M=${r.M} per MIS strategy), trials T=${r.T}, quadrature Q=${r.Q}.`);
  console.log(`# reference I quadrature=${f6(r.refQuad)} analytic=${f6(r.refAnalytic)} (should match; validates integrand/reference).`);
  console.log("estimator mean rmse   (mean over T trials; all unbiased in expectation; finite-N rare-tail variance differs)");
  console.log(`uniformOnly  mean=${f6(r.uniform.mean)} rmse=${f4(r.uniform.rmse)}`);
  console.log(`lobeOnly     mean=${f6(r.lobe.mean)} rmse=${f4(r.lobe.rmse)}`);
  console.log(`misBalance   mean=${f6(r.misBalance.mean)} rmse=${f4(r.misBalance.rmse)}`);
  console.log(`misPower     mean=${f6(r.misPower.mean)} rmse=${f4(r.misPower.rmse)}`);
  console.log("# expAL done. Single strategies each have a blind spot (uniform: sharp lobe; lobe: broad ambient tails); balance/power MIS combine both distributions robustly at equal sample budget.");
}

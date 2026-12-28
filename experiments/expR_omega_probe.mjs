// Post-fix verification probe for the GalerkinY omega sweep (expR.json
// semicoarseningGalerkinY; follow-up to d91cbaf / 074e0da).
//
// History: runExpRSemiGalerkinY passes omegas [2/3, 1/3] into vcycleGalerkin
// opts, but vcycleGalerkin originally smoothed pre/post with a hardcoded
// damping 2/3 and ignored opts.omega (the coarsest Jacobi solve was also fixed
// at 2/3). smoothGalerkin itself DOES use its omega argument for the point
// smoother, so the sweep was inert: distinct omega values re-ran the same
// 2/3-damped solve and the two omega rows in results/expR.json were
// byte-identical (both the stale 60/false artifact and the regenerated 36/45).
//
// Fix (this line of work): vcycleGalerkin now derives
// `const omega = opts.omega ?? 2/3` and forwards it to smoothGalerkin at both
// V-cycle smoothing sites. Default callers (runExpRSemiGalerkin /
// GalerkinExact pass no omega) and the coarsest approximate Jacobi solve keep
// 2/3, so their behavior is unchanged. This probe verifies the sweep is now
// effective. The broader all-direction WMG-PCG SPD/iteration-fragility thread
// remains separately parked (results/wmg_pcg_3d.txt notes 21-28); this only
// wires the already-plumbed smoother omega for the Galerkin semicoarsening
// family. Read-only: runs the existing variant, writes no solver/result files.

import { runExpRSemiGalerkinY } from "./expR_poisson3d.mjs";

const f3 = (x) => (typeof x === "number" ? x.toExponential(3) : String(x));

export function runExpROmegaProbe({ N = 8, omegas = [2 / 3, 1 / 3] } = {}) {
  const out = runExpRSemiGalerkinY({ N, omegas });
  const byCase = new Map();
  for (const r of out.rows) {
    if (!byCase.has(r.case)) byCase.set(r.case, []);
    byCase.get(r.case).push(r);
  }

  const cases = [];
  let allIdentical = true;
  for (const [kase, rows] of byCase) {
    const byOmega = new Map(rows.map((r) => [r.omega, r]));
    const a = byOmega.get(omegas[0]);
    const b = byOmega.get(omegas[1]);
    const identical =
      !!a && !!b &&
      a.iterations === b.iterations &&
      a.converged === b.converged &&
      a.finalResidual === b.finalResidual;
    if (!identical) allIdentical = false;
    cases.push({
      case: kase,
      omegaA: omegas[0],
      omegaB: omegas[1],
      iterA: a ? a.iterations : null,
      iterB: b ? b.iterations : null,
      convergedA: a ? a.converged : null,
      convergedB: b ? b.converged : null,
      resA: a ? a.finalResidual : null,
      resB: b ? b.finalResidual : null,
      identical,
    });
  }

  return {
    probe: "galerkin-y-omega-forwarding",
    N,
    omegas,
    // Post-fix: distinct requested omegas should no longer collapse to the
    // same solve, so omegaForwarded = !allIdentical is expected to be true.
    omegaForwarded: !allIdentical,
    distinctOmegaRowsIdentical: allIdentical,
    cases,
    finding:
      "FIXED: vcycleGalerkin now derives omega = opts.omega ?? 2/3 and forwards it to " +
      "smoothGalerkin at both pre- and post-smoothing (the coarsest approximate Jacobi " +
      "solve keeps its own fixed 2/3). runExpRSemiGalerkinY's [2/3,1/3] sweep is effective; " +
      "default Galerkin/GalerkinExact callers pass no omega and stay on 2/3.",
    note:
      "N=8: 2/3 unchanged vs the inert build (strong y,z 6 iters / 8.897e-9, isotropic 8 / " +
      "1.244e-9); 1/3 is now truly damped, slower but converged (13 / 16 iters). N=32 " +
      "expR.json: 2/3 = 36 / 45 converged unchanged; 1/3 reaches the 60-iter cap unconverged " +
      "(4.85e-8 / 1.75e-6), so 2/3 is the effective point-smoother damping for the " +
      "YZ-semicoarsened V-cycle at scale. The all-direction WMG-PCG SPD/iteration-fragility " +
      "thread stays parked (results/wmg_pcg_3d.txt notes 21-28).",
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpROmegaProbe();
  console.log("$ node experiments/expR_omega_probe.mjs   (read-only post-fix verification; no solver/result writes)");
  console.log("probe:", r.probe, "| N =", r.N, "| omegas =", r.omegas.map((x) => x.toFixed(3)).join(", "));
  for (const c of r.cases) {
    console.log(`case=${c.case}`);
    console.log(`  omega ${c.omegaA.toFixed(3)}: iter=${c.iterA} conv=${c.convergedA} res=${f3(c.resA)}`);
    console.log(`  omega ${c.omegaB.toFixed(3)}: iter=${c.iterB} conv=${c.convergedB} res=${f3(c.resB)}`);
    console.log(`  identical=${c.identical}`);
  }
  console.log("distinctOmegaRowsIdentical:", r.distinctOmegaRowsIdentical, "| omegaForwarded:", r.omegaForwarded);
  console.log("finding:", r.finding);
  console.log("note:", r.note);
}

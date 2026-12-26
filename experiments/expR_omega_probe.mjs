// Read-only diagnostic probe for the GalerkinY omega sweep (follow-up to the
// expR.json semicoarseningGalerkinY rows committed in d91cbaf).
//
// runExpRSemiGalerkinY({ omegas: [2/3, 1/3] }) passes `omega` inside the
// vcycleGalerkin opts, but vcycleGalerkin never reads opts.omega: it calls
// smoothGalerkin(..., 2/3, smoother) with a hardcoded damping at both
// pre-smoothing (line ~907) and post-smoothing (line ~929), and the coarsest
// Jacobi solve is also fixed at 2/3. smoothGalerkin itself DOES use its omega
// argument for the point smoother. The sweep is therefore inert: distinct
// omega values re-run the same damped solve, which is why the two omega rows
// in results/expR.json are byte-identical (both the stale 60/false artifact
// and the regenerated 36/45 output).
//
// This module characterizes that behavior additively. It does NOT modify the
// solver, change defaults, or regenerate expR reference results. The actual
// forwarding fix (use opts.omega ?? 2/3 in vcycleGalerkin) plus a GalerkinY
// re-run are left to the owner: Galerkin/WMG PCG iteration counts are
// SPD-boundary fragile and the stability thread is parked
// (results/wmg_pcg_3d.txt, 追記 21-28).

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
    // Behavioral proxy: if distinct requested omegas yield identical rows,
    // the parameter is not observably forwarded/effective.
    omegaForwarded: !allIdentical,
    distinctOmegaRowsIdentical: allIdentical,
    cases,
    rootCause:
      "vcycleGalerkin (expR_poisson3d.mjs) smooths with smoothGalerkin(u,f,level,chain,nu,2/3,smoother) " +
      "at both pre- and post-smoothing and does not forward opts.omega; the coarsest Jacobi solve also " +
      "uses fixed damping 2/3. runExpRSemiGalerkinY passes omega in opts, so the [2/3,1/3] sweep re-runs " +
      "the same 2/3-damped deterministic solve.",
    recommendedFix:
      "In vcycleGalerkin derive omega = opts.omega ?? 2/3 and forward it to smoothGalerkin (and decide " +
      "coarsest-solve damping), then re-run GalerkinY. NOT applied here: Galerkin/WMG PCG iteration counts " +
      "are SPD-boundary fragile and the stability thread is parked (results/wmg_pcg_3d.txt 追記21-28); " +
      "changing damping changes reference R results and needs owner validation.",
  };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpROmegaProbe();
  console.log("$ node experiments/expR_omega_probe.mjs   (read-only diagnostic; no solver/result writes)");
  console.log("probe:", r.probe, "| N =", r.N, "| omegas =", r.omegas.map((x) => x.toFixed(3)).join(", "));
  for (const c of r.cases) {
    console.log(`case=${c.case}`);
    console.log(`  omega ${c.omegaA.toFixed(3)}: iter=${c.iterA} conv=${c.convergedA} res=${f3(c.resA)}`);
    console.log(`  omega ${c.omegaB.toFixed(3)}: iter=${c.iterB} conv=${c.convergedB} res=${f3(c.resB)}`);
    console.log(`  identical=${c.identical}`);
  }
  console.log("distinctOmegaRowsIdentical:", r.distinctOmegaRowsIdentical, "| omegaForwarded:", r.omegaForwarded);
  console.log("rootCause:", r.rootCause);
  console.log("recommendedFix:", r.recommendedFix);
}

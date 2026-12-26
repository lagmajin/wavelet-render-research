import { adaptiveRender, groundTruth, mseGT, runExpBNeighbor, runExpBBaseLevel, runExpBFinestBase } from "../experiments/expB_adaptive_sampling.mjs";
import { adaptiveRender3D, groundTruth3D, mseGT3D, runExpB3D, runExpB3DBaseSweep, runExpB3DSplitSweep, runExpB3DSelector, runExpB3DProbeSelector } from "../experiments/expB3d_adaptive_sampling.mjs";
import { FIELDS } from "../src/fields.mjs";

let failed = 0;
function check(name, ok, detail = "") {
  if (!ok) {
    failed++;
    console.error(`FAIL ${name} ${detail}`);
  } else {
    console.log(`ok   ${name}`);
  }
}

const finite = (a) => a.every(Number.isFinite);

// Regression: the default pilot path must be unchanged.
{
  const field = FIELDS.scene.fn;
  const gt = groundTruth(field);
  const { img, spent } = adaptiveRender(field, 256, 100);
  const err = Math.sqrt(mseGT(img, gt));
  check("pilot regression (scene N=256 seed 100)", Math.abs(err - 0.10458) < 1e-4, err.toFixed(6));
  check("pilot respects the budget", spent <= 256, `spent ${spent}`);
}

// Single-sample leaves: the estimator has to be finite and positive on a
// smooth field, and the budget must still be respected.
{
  const field = FIELDS.smooth.fn;
  const opts = { varianceMode: "neighbor", initSamples: 1, minSamplesToSplit: 1, splitSamples: 1, allowSingleSample: true };
  const { img, leafList, leaves, spent } = adaptiveRender(field, 64, 7, opts);
  check("single-sample render: every leaf has >=1 sample", leafList.every((b) => b.n >= 1));
  check(
    "single-sample render: predicted variance finite/positive where n=1",
    leafList.filter((b) => b.n === 1).every((b) => Number.isFinite(b.predVar) && b.predVar > 0),
  );
  check("single-sample render is finite", finite(img));
  check("single-sample respects the budget", spent <= 64, `spent ${spent}`);
}

// A constant field must not produce NaN through the zero-variance path.
{
  const field = () => 0.5;
  const gt = groundTruth(field);
  const { img, spent } = adaptiveRender(field, 256, 3, {
    varianceMode: "neighbor",
    initSamples: 1,
    minSamplesToSplit: 1,
    splitSamples: 1,
    allowSingleSample: true,
  });
  const err = Math.sqrt(mseGT(img, gt));
  check("constant field: finite error", Number.isFinite(err) && err === 0, err.toFixed(6));
  check("constant field: budget respected", spent <= 256, `spent ${spent}`);
}

// The comparison table is finite and every mode covers every budget.
{
  const out = runExpBNeighbor({ seeds: 2, budgets: [256, 1024], fieldNames: ["scene", "smooth"] });
  check("runExpBNeighbor: two fields", out.fields.length === 2);
  check("runExpBNeighbor: seven modes", out.modes.length === 7);
  let ok = true;
  for (const f of out.fields) {
    for (const m of f.modes) {
      if (m.budgets.length !== 2 || !finite(m.rmse) || !finite(m.std)) ok = false;
    }
  }
  check("runExpBNeighbor: finite RMSE curves", ok);
}

// The base level is reduced when it would consume more than a quarter of the
// budget, so a fine base request still respects the budget and stays finite.
{
  const field = FIELDS.scene.fn;
  const gt = groundTruth(field);
  const { img, spent } = adaptiveRender(field, 1024, 11, {
    varianceMode: "neighbor",
    initSamples: 1,
    minSamplesToSplit: 1,
    splitSamples: 2,
    allowSingleSample: true,
    baseLevel: 5,
  });
  const err = Math.sqrt(mseGT(img, gt));
  check("base-level guard: budget respected", spent <= 1024, `spent ${spent}`);
  check("base-level guard: finite error", Number.isFinite(err));
}

// The base-level study exposes the expected configs and finite curves.
{
  const out = runExpBBaseLevel({ seeds: 2, budgets: [4096], fieldNames: ["scene"] });
  check("runExpBBaseLevel: four configs", out.configs.length === 4);
  let ok = out.fields[0].configs.every((c) => c.budgets.length === 1 && finite(c.rmse) && finite(c.std));
  check("runExpBBaseLevel: finite curves", ok);
}

// The budget-adaptive base study exposes the expected configs and finite curves.
{
  const out = runExpBFinestBase({ seeds: 2, budgets: [4096, 16384], fieldNames: ["scene"] });
  check("runExpBFinestBase: four configs", out.configs.length === 4);
  let ok = out.fields[0].configs.every((c) => c.budgets.length === 2 && finite(c.rmse) && finite(c.std));
  check("runExpBFinestBase: finite curves", ok);
}

// The 50% base cap still leaves room for refinement and respects the budget.
{
  const field = FIELDS.scene.fn;
  const gt = groundTruth(field);
  const { img, spent } = adaptiveRender(field, 1024, 13, {
    varianceMode: "neighbor",
    initSamples: 1,
    minSamplesToSplit: 1,
    splitSamples: 2,
    allowSingleSample: true,
    baseLevel: 7,
    baseBudgetFrac: 0.5,
  });
  const err = Math.sqrt(mseGT(img, gt));
  check("base-budget cap: budget respected", spent <= 1024, `spent ${spent}`);
  check("base-budget cap: finite error", Number.isFinite(err));
}

// The 3D octree renderer is finite, respects the budget, and the study exposes four configs.
{
  const field = () => 0.5;
  const gt = groundTruth3D(field);
  const { img, spent } = adaptiveRender3D(field, 256, 5, {
    varianceMode: "neighbor",
    initSamples: 1,
    minSamplesToSplit: 1,
    splitSamples: 2,
    allowSingleSample: true,
    baseLevel: 6,
    baseBudgetFrac: 0.5,
  });
  const err = Math.sqrt(mseGT3D(img, gt));
  check("3D constant field: finite error", Number.isFinite(err) && err === 0, err.toFixed(6));
  check("3D constant field: budget respected", spent <= 256, `spent ${spent}`);
}

{
  const out = runExpB3D({ seeds: 2, budgets: [4096], fieldNames: ["scene"] });
  check("runExpB3D: four configs", out.configs.length === 4);
  let ok = out.fields[0].configs.every((c) => c.budgets.length === 1 && finite(c.rmse) && finite(c.std));
  check("runExpB3D: finite curves", ok);
}

{
  const out = runExpB3DBaseSweep({ seeds: 2, budgets: [4096], fieldNames: ["scene"] });
  check("runExpB3DBaseSweep: four base-count configs", out.configs.length === 4);
  check("runExpB3DBaseSweep: base-count keys", out.configs.join(",") === "one-n1-q50-s2,one-n2-q50-s2,one-n4-q50-s2,one-n8-q50-s2");
  let ok = out.fields[0].configs.every((c) => c.budgets.length === 1 && finite(c.rmse) && finite(c.std));
  check("runExpB3DBaseSweep: finite curves", ok);
}

{
  const out = runExpB3DSplitSweep({ seeds: 2, budgets: [4096], fieldNames: ["scene"] });
  check("runExpB3DSplitSweep: four base/split configs", out.configs.length === 4);
  check("runExpB3DSplitSweep: base/split keys", out.configs.join(",") === "one-n4-q50-s2,one-n4-q50-s4,one-n8-q50-s2,one-n8-q50-s4");
  let ok = out.fields[0].configs.every((c) => c.budgets.length === 1 && finite(c.rmse) && finite(c.std));
  check("runExpB3DSplitSweep: finite curves", ok);
}

{
  const out = runExpB3DSelector({ seeds: 2, budgets: [4096, 65536], fieldNames: ["scene", "checker"] });
  check("runExpB3DSelector: two fields", out.fields.length === 2);
  check("runExpB3DSelector: probe separates smooth from checker", out.fields[0].probeBigFraction <= 0.1 && out.fields[1].probeBigFraction > 0.1);
  check("runExpB3DSelector: low-budget checker uses pilot", out.fields[1].selector[0].choice === "pilot");
  check("runExpB3DSelector: 65536 uses probe-safe configs", out.fields[0].selector[1].choice === "one-n1-q50-s2-55" && out.fields[1].selector[1].choice === "one-n8-q50-s2-51");
  check("runExpB3DSelector: near-oracle within 3e-3", out.fields.every((f) => f.selector.every((s) => s.nearOracle)));
  let ok = out.fields.every((f) => f.selector.every((s) => Number.isFinite(s.rmse) && Number.isFinite(s.oracle) && Number.isFinite(s.std) && Number.isFinite(s.oracleGap)));
  check("runExpB3DSelector: finite curves", ok);
}

{
  const out = runExpB3DProbeSelector({ seeds: 2, budgets: [4096, 65536], fieldNames: ["scene", "smooth", "checker"] });
  check("runExpB3DProbeSelector: three fields", out.fields.length === 3);
  check("runExpB3DProbeSelector: regimes separate scene/smooth/checker", out.fields[0].regime === "piecewise-smooth" && out.fields[1].regime === "smooth" && out.fields[2].regime === "high-frequency");
  check("runExpB3DProbeSelector: scene 4096 uses split 4 and 65536 uses split 2", out.fields[0].selector[0].choice === "one-n1-q50-s4-55" && out.fields[0].selector[1].choice === "one-n1-q50-s2-55");
  check("runExpB3DProbeSelector: smooth uses n1/s2-55", out.fields[1].selector.every((s) => s.choice === "one-n1-q50-s2-55"));
  check("runExpB3DProbeSelector: checker low budget uses pilot", out.fields[2].selector[0].choice === "pilot");
  check("runExpB3DProbeSelector: scale sweep keeps regimes", out.fields.every((f) => f.probeScaleSweep.every((p) => p.regime === f.regime)));
  check("runExpB3DProbeSelector: near-oracle within 3e-3", out.fields.every((f) => f.selector.every((s) => s.nearOracle)));
  let ok = out.fields.every((f) => f.selector.every((s) => Number.isFinite(s.rmse) && Number.isFinite(s.oracle) && Number.isFinite(s.std) && Number.isFinite(s.oracleGap)) && f.probeScaleSweep.every((p) => Number.isFinite(p.bigFraction) && Number.isFinite(p.edgeMedianRatio)));
  check("runExpB3DProbeSelector: finite curves", ok);
}

if (failed > 0) {
  console.error(`${failed} check(s) failed`);
  process.exit(1);
}
import { cmfAt, wavelengthGrid, cmfGrid, xyzOf, xyYOf, labOf, deltaE00 } from "../src/spectrum.mjs";
import { runExpX } from "../experiments/expX_led_spd.mjs";

let failed = 0;
function check(name, ok, detail = "") {
  if (!ok) { failed++; console.error(`FAIL ${name} ${detail}`); }
  else console.log(`ok   ${name}`);
}

// CMF sanity: y-bar peaks at 555 nm with value 1.
check("y-bar near 555 ~0.995 (10nm table peak)", Math.abs(cmfAt(555)[1] - 0.995) < 0.002, cmfAt(555)[1]);
check("z-bar(700+)~0", cmfAt(720)[2] < 1e-9, cmfAt(720)[2]);

// Equal-energy white has xy = (1/3, 1/3) by construction of the CMF
// normalisation sum(x)=sum(y)=sum(z) approximately on the full grid.
{
  const waves = wavelengthGrid(128);
  const cmf = cmfGrid(waves);
  const step = waves[1] - waves[0];
  const flat = new Float64Array(128).fill(1);
  const [x, y] = xyYOf(xyzOf(flat, cmf, step));
  check("equal-energy xy ~ (1/3,1/3)", Math.abs(x - 1 / 3) < 0.01 && Math.abs(y - 1 / 3) < 0.01, `${x},${y}`);
}

// DeltaE00: identity = 0, and a known Sharma et al. test pair.
check("dE00 identical = 0", deltaE00([50, 2.5, 0], [50, 2.5, 0]) === 0);
{
  const got = deltaE00([50, 2.5, 0], [73, 25, -18]); // Sharma pair 21 reference 27.1492 (approx table)
  check("dE00 Sharma-ish magnitude", got > 20 && got < 35, got);
}
// Lab of the reference white itself is (100, 0, 0).
{
  const w = [95.047, 100, 108.883];
  const lab = labOf(w, w);
  check("Lab(white) = (100,0,0)", Math.abs(lab[0] - 100) < 1e-9 && Math.abs(lab[1]) < 1e-9 && Math.abs(lab[2]) < 1e-9, lab);
}

// Experiment X smoke checks: exact at K=N would be identity; at K=64 errors
// are finite, and no NaN anywhere.
{
  const r = runExpX({ reps: 3 });
  const data = r.rows.filter((x) => x.method !== "original");
  check("expX: all rows finite", data.every((x) => Number.isFinite(x.dEmax) && Number.isFinite(x.relL2)));
  const k64 = data.filter((x) => x.K === 64 && x.spd !== "laser");
  check("expX: smooth SPD K=64 dEmax < 5", k64.every((x) => x.dEmax < 5), k64.map((x) => x.dEmax).join(","));
  check("expX: methods present", ["magnitude", "contribW", "contribP", "uniform"].every((m) => data.some((x) => x.method === m)));
  const laser = data.filter((x) => x.spd === "laser");
  check("expX: laser rows present", laser.length === 24);
  check("expX: laser low-K magnitude rings negative", laser.some((x) => x.method === "magnitude" && x.K === 8 && x.negCount > 0 && x.negMinRel < -0.05));
  check("expX: laser contribution mitigates negatives", laser.filter((x) => x.method === "contribW" && [2, 4, 8].includes(x.K)).every((x) => x.negMinRel > -0.05));
  check("expX: laser wavelet converges by K=32", [32, 64].every((K) => laser.filter((x) => x.K === K && x.method !== "uniform").every((x) => x.negCount === 0 && x.dEmax < 1)));
  check("expX: laser uniform misses narrow lines", laser.some((x) => x.method === "uniform" && x.K === 8 && x.bluePeakRatio < 0.01 && x.dEmax > 50));
}

if (failed > 0) { console.error(`\n${failed} check(s) failed`); process.exit(1); }
console.log("\nall spectrum checks passed");

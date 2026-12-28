import assert from "node:assert/strict";
import { runExpW } from "../experiments/expW_packet_best_basis.mjs";
import { runExpW4D } from "../experiments/expW2_packet_4d.mjs";
import { sceneField } from "../src/fields.mjs";

const near = (a, b) => assert.ok(Math.abs(a-b) < 1e-9 * Math.max(1, Math.abs(b)), [a,b].join(" != "));
for (const row of runExpW({ taus: [1e-2, 1e-5] }).rows) {
  near(row.bestBasisCost, row.bestBasisError2 + row.tau * row.kept);
  near(row.gain * row.bestBasisError2, row.standardError2);
}

// On a 2^4 grid there are just two representations, raw and the
// tensor product of four orthonormal two-point Haar transforms.
const raw = Array.from({ length: 16 }, (_, i) => {
  const sample = bit => ((i >> bit & 1) + 0.5) / 2;
  return sceneField((sample(3) + sample(1)/2) % 1, (sample(2) + sample(0)/2) % 1);
});
const haar = raw.map((_, j) => raw.reduce((s, x, i) => {
  let sign = 1;
  for (let mask = i & j; mask; mask &= mask-1) sign = -sign;
  return s + x * sign / 4;
}, 0));
let mixed = false;
for (const row of runExpW4D({ dims: [2,2,2,2], taus: [0, 0.001, 0.05, 1, 100] }).rows) {
  const options = [raw, haar].map(v => {
    const energy = v.map(x => x*x);
    const kept = energy.filter(x => x > row.tau).length;
    const d = energy.filter(x => x <= row.tau).reduce((a,b) => a+b, 0);
    return { kept, d, cost: d+row.tau*kept };
  }).sort((a,b) => a.cost-b.cost);
  near(row.bestBasisCost, options[0].cost);
  near(row.bestBasisError2, options[0].d);
  if (row.tau > 0) assert.equal(row.kept, options[0].kept);
  if (row.kept && row.bestBasisError2 > 0) mixed = true;
}
assert.ok(mixed);
console.log("Packet distortion checks passed");

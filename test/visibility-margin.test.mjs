import assert from "node:assert/strict";
import { runExpKTimeMargin } from "../experiments/expK_visibility.mjs";

for (const motion of [
  { N: 64, frames: 24, vx: 0.01, vy: 0.006 },
  { N: 64, frames: 24, vx: -0.008, vy: 0.004 },
  { N: 32, frames: 8, vx: 0, vy: 0 },
  { N: 64, frames: 24, vx: 0.01, vy: 0.006, rebuildEvery: 2 },
]) {
  const { rows } = runExpKTimeMargin({ ...motion, validate: true });
  const wrong = rows.reduce((sum, row) => sum + row.misclassifiedLeaves, 0);
  assert.equal(wrong, 0, JSON.stringify({ motion, wrong }));
}
console.log("visibility margin checks passed");

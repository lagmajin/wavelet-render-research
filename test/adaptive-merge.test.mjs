import assert from "node:assert/strict";
import { adaptiveRender } from "../experiments/expB_adaptive_sampling.mjs";
import { FIELDS } from "../src/fields.mjs";

const field = FIELDS.scene.fn;
for (const shrink of [0, 2]) {
  const plain = adaptiveRender(field, 1024, 1, { merge: false, shrink });
  const merged = adaptiveRender(field, 1024, 1, { merge: true, shrink });
  assert.ok(merged.leaves < plain.leaves, JSON.stringify({ shrink, plain: plain.leaves, merged: merged.leaves }));
  assert.equal(merged.spent, plain.spent);
  assert.ok(merged.img.every(Number.isFinite));
}
console.log("adaptive merge checks passed");

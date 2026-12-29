// Discrete box integral from an existing orthonormal Haar pyramid.
import assert from "node:assert/strict";
import { pyramid, sumRange } from "../src/haar_interval.mjs";

console.log("N queries maxReads symmetricReads fullReads maxAbsError");
for (const n of [8, 32, 256, 65536]) {
  const x = Float64Array.from({ length: n }, (_, i) => (i * 37 % 113) - 56);
  const p = pyramid(x);
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + x[i];
  let count = 0, maxReads = 0, error = 0;
  function check(l, r) {
    const [sum, reads] = sumRange(p, l, r);
    error = Math.max(error, Math.abs(sum - (prefix[r] - prefix[l])));
    maxReads = Math.max(maxReads, reads);
    count++;
    return reads;
  }
  if (n <= 256) {
    for (let l = 0; l <= n; l++)
      for (let r = l; r <= n; r++) check(l, r);
  } else {
    for (let l = 0; l < n; l++) check(l, l + (7919 * l) % (n - l + 1));
  }
  const m = Math.log2(n);
  assert.equal(check(1, n - 3), 2 * m);
  const symmetric = check(1, n - 1), full = check(0, n);
  assert.equal(symmetric, 2 * m - 1);
  assert.equal(full, 1);
  assert.equal(maxReads, 2 * m);
  assert.ok(error < 1e-9);
  console.log(n, count, maxReads, symmetric, full, error.toExponential(3));
}

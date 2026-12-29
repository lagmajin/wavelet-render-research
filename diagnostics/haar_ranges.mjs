import assert from "node:assert/strict";
import { pyramid, sumRange, sumRanges } from "../src/haar_interval.mjs";

function fixture(n) {
  const x = Float64Array.from({ length: n }, (_, i) => (37 * i % 113) - 56);
  const p = pyramid(x);
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + x[i];
  return ranges => {
    const [sum, reads] = sumRanges(p, ranges);
    let exact = 0, separate = 0;
    for (const [l, r] of ranges) {
      exact += prefix[r] - prefix[l];
      separate += sumRange(p, l, r)[1];
    }
    assert.ok(Math.abs(sum - exact) < 1e-8);
    assert.ok(reads <= separate);
    return [separate, reads];
  };
}

const small = fixture(8);
for (let a = 0; a <= 8; a++)
  for (let b = a; b <= 8; b++)
    for (let c = 0; c <= 8; c++)
      for (let d = c; d <= 8; d++) small([[a, b], [c, d]]);

console.log("N pattern intervals separate joint");
for (const n of [256, 65536]) {
  const check = fixture(n);
  for (const [name, count, range] of [
    ["tiles", 64, i => [i*n/64, (i+1)*n/64]],
    ["stripes", 64, i => [4*i+1, 4*i+3]],
    ["single", 1, () => [1, n-3]],
  ]) {
    const [before, after] = check(Array.from({ length: count }, (_, i) => range(i)));
    if (name === "tiles") assert.equal(after, 1);
    if (name === "single") assert.equal(before, after);
    console.log(n, name, count, before, after);
  }
}

// Discrete box integral from an existing orthonormal Haar pyramid.
import assert from "node:assert/strict";
import { dwt1, HAAR } from "../src/wavelets.mjs";

function pyramid(x) {
  const levels = [];
  while (x.length > 1) {
    const { a, d } = dwt1(x, HAAR.h);
    levels.push(d);
    x = a;
  }
  return { levels, dc: x[0] };
}

function sumRange({ levels, dc }, l, r) {
  const n = 2 ** levels.length;
  if (l === r) return [0, 0];
  let sum = dc * (r - l) / Math.sqrt(n);
  let reads = 1;
  let width = 1;
  for (const details of levels) {
    width *= 2;
    const left = Math.floor(l / width);
    const right = Math.floor(r / width);
    const tent = t => Math.min(t % width, width - t % width);
    // Subtract the two primitive values before fetching a shared detail.
    const a = tent(l), b = tent(r);
    if (left === right) {
      if (a !== b) {
        sum += details[left] * (b - a) / Math.sqrt(width);
        reads++;
      }
    } else {
      if (a) {
        sum -= details[left] * a / Math.sqrt(width);
        reads++;
      }
      if (b) {
        sum += details[right] * b / Math.sqrt(width);
        reads++;
      }
    }
  }
  return [sum, reads];
}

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

import assert from "node:assert/strict";
import { pyramid, sumRanges, sumRange, compileRanges } from "../src/haar_interval.mjs";

const n = 65536;
const inputs = Array.from({length: 8}, (_, k) =>
  Float64Array.from({length: n}, (_, i) => (37*i + 11*k) % 113 - 56));
const frames = inputs.map(pyramid);
const ranges = Array.from({length: 64}, (_, i) => [4*i+1, 4*i+3]);
const depth = Math.log2(n);
const plan = compileRanges(depth, ranges);
assert.throws(() => plan(pyramid([1, 2])), RangeError);

function independent(frame) {
  let sum = 0;
  for (const [l, r] of ranges) sum += sumRange(frame, l, r)[0];
  return sum;
}

for (let i = 0; i < frames.length; i++) {
  const ref = ranges.reduce((s, [l, r]) => s + inputs[i].slice(l, r).reduce((a,b) => a+b), 0);
  for (const answer of [plan(frames[i]), independent(frames[i]), sumRanges(frames[i], ranges)[0]])
    assert.ok(Math.abs(answer - ref) < 1e-8);
}

console.log("frames separate_us joint_us compile_apply_us cached_us");
for (const count of [1, 8, 64]) {
  const methods = [() => independent, () => f => sumRanges(f, ranges)[0],
    () => compileRanges(depth, ranges), () => plan];
  const samples = methods.map(() => []);
  for (let round = 0; round < 12; round++) {
    let reference;
    for (let j = 0; j < methods.length; j++) {
      const id = (j + round) % methods.length;
      let checksum = 0;
      const start = performance.now();
      for (let run = 0; run < 16; run++) {
        const apply = methods[id]();
        for (let i = 0; i < count; i++) checksum += apply(frames[i % frames.length]);
      }
      const us = (performance.now() - start) * 1000 / 16;
      reference ??= checksum;
      assert.ok(Math.abs(reference - checksum) < 1e-6);
      if (round >= 3) samples[id].push(us);
    }
  }
  console.log(count, ...samples.map(row => row.sort((a,b) => a-b)[4].toFixed(2)));
}

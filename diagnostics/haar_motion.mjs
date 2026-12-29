// Current-frame baseline plus signed endpoint corrections. No temporal reuse of signal values.
import assert from "node:assert/strict";
import { pyramid, sumRange, compileRanges } from "../src/haar_interval.mjs";

const n = 65536, depth = Math.log2(n);
const base = Array.from({length: 64}, (_, i) => [1024*i+11, 1024*i+989]);
const apply = compileRanges(depth, base);
const frames = Array.from({length: 8}, (_, k) => {
  const x = Float64Array.from({length: n}, (_, i) => (37*i+11*k)%113-56);
  const p = new Float64Array(n+1);
  for (let i = 0; i < n; i++) p[i+1] = p[i]+x[i];
  return { signal: pyramid(x), p };
});

function difference(signal, a, b) {
  if (a === b) return 0;
  return a < b ? sumRange(signal, a, b)[0] : -sumRange(signal, b, a)[0];
}

function corrected(signal, changes) {
  let total = apply(signal);
  for (const [id, l, r] of changes) {
    const [a, b] = base[id];
    total += difference(signal, b, r) - difference(signal, a, l);
  }
  return total;
}

console.log("moved separate_us rebuild_us correct_us");
for (const moved of [1, 8, 32, 64]) {
  const cases = frames.map(({signal, p}, k) => {
    const ranges = base.slice(), changes = [];
    for (let j = 0; j < moved; j++) {
      const id = (13*j+7*k)%64;
      const [a,b] = base[id];
      const l = a+2*k-7, r = b+7-2*k;
      changes.push([id,l,r]);
      ranges[id] = [l,r];
    }
    const ref = ranges.reduce((s,[l,r]) => s+p[r]-p[l],0);
    const methods = [
      () => ranges.reduce((s,[l,r]) => s+sumRange(signal,l,r)[0],0),
      () => compileRanges(depth,ranges)(signal),
      () => corrected(signal,changes),
    ];
    for (const method of methods) assert.ok(Math.abs(method()-ref) < 1e-8);
    return methods;
  });
  const samples = [[],[],[]];
  for (let rep = 0; rep < 12; rep++) {
    let reference;
    for (let j = 0; j < 3; j++) {
      const id = (rep+j)%3;
      let total = 0;
      const start = performance.now();
      for (let i = 0; i < 32; i++) total += cases[i%8][id]();
      const us = (performance.now()-start)*1000/32;
      reference ??= total;
      assert.ok(Math.abs(total-reference) < 1e-6);
      if (rep >= 3) samples[id].push(us);
    }
  }
  console.log(moved, ...samples.map(row => row.sort((a,b) => a-b)[4].toFixed(2)));
}

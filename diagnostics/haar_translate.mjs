import assert from "node:assert/strict";
import { pyramid, sumRange } from "../src/haar_interval.mjs";

// Change of [a,b) under positive translation h, with b+h <= N.
function delta({levels}, a, b, h) {
  let sum = 0, reads = 0, width = 1;
  const ends = [a, b, a+h, b+h];
  // Group the two inner endpoints in ascending order even if h > b-a.
  if (ends[1] > ends[2]) [ends[1], ends[2]] = [ends[2], ends[1]];
  for (const details of levels) {
    if (Math.floor(a/width) === Math.floor((b+h-1)/width)) break;
    width *= 2;
    let index = -1, weight = 0;
    for (let k = 0; k < 4; k++) {
      const t = ends[k], i = Math.floor(t/width), u = t % width;
      if (i !== index) {
        if (weight) {
          sum += details[index] * weight / Math.sqrt(width);
          reads++;
        }
        index = i;
        weight = 0;
      }
      weight += (k === 0 || k === 3 ? 1 : -1) * Math.min(u, width-u);
    }
    if (weight) {
      sum += details[index] * weight / Math.sqrt(width);
      reads++;
    }
  }
  return [sum, reads];
}

function fixture(n) {
  const x = Float64Array.from({length:n}, (_,i) => (i*37 % 113)-56);
  const p = pyramid(x);
  const prefix = new Float64Array(n+1);
  for (let i=0; i<n; i++) prefix[i+1] = prefix[i]+x[i];
  return (a,b,h) => {
    const [value,reads] = delta(p,a,b,h);
    const [right,r] = sumRange(p,b,b+h);
    const [left,l] = sumRange(p,a,a+h);
    const exact = prefix[b+h]-prefix[a+h]-prefix[b]+prefix[a];
    assert.ok(Math.abs(value-exact)<1e-9 && Math.abs(right-left-exact)<1e-9);
    assert.ok(reads <= r+l);
    return [r+l,reads];
  };
}

const small = fixture(32);
for (let a=0; a<32; a++)
  for (let b=a+1; b<=32; b++)
    for (let h=0; h<=32-b; h++) small(a,b,h);

console.log("N start length shift separate grouped");
for (const n of [256,65536]) {
  const check = fixture(n);
  assert.equal(check(n/2-4, n/2+2, 1)[1], 2*Math.log2(n)-1);
  for (const a of [1,n/2-4]) {
    for (const h of [1,3,9]) console.log(n,a,6,h,...check(a,a+6,h));
  }
}

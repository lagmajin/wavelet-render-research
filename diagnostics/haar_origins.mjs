import assert from "node:assert/strict";
import { pyramid } from "../src/haar_interval.mjs";

// Unit translation of [a,b) requires x[b] - x[a].
function difference({levels}, a, b) {
  let sum = 0, reads = 0, w = 1;
  for (const details of levels) {
    w *= 2;
    const i = Math.floor(a/w), j = Math.floor(b/w);
    const sa = a%w < w/2 ? 1 : -1, sb = b%w < w/2 ? 1 : -1;
    if (i === j) {
      sum += (sb-sa)*details[i]/Math.sqrt(w);
      reads++;
      break;
    }
    sum += (sb*details[j]-sa*details[i])/Math.sqrt(w);
    reads += 2;
  }
  return [sum, reads];
}

function depth(a,b) {
  return 32-Math.clz32(a^b);
}

for (const n of [32,256,65536]) {
  const shift = Math.round(n/3);
  const x = Float64Array.from({length:n}, (_,i) => i*37%113-56);
  const plans = [0,shift].map(s => pyramid(Float64Array.from(x,(_,i)=>x[(i+s)%n])));
  for (let w=2; w<=n; w*=2)
    assert.equal(Math.min(shift%w,w-shift%w), Math.round(w/3));
  console.log("N distance baseline_max two_max bound");
  for (let gap=1; gap<n; gap++) {
    if (n>256 && ![1,6,21,1000].includes(gap)) continue;
    let baseline = 0, pair = 0;
    const bound = 2*Math.min(Math.log2(n), Math.ceil(Math.log2(3*gap-1)))-1;
    for (let a=0; a<n-gap; a++) {
      const b = a+gap;
      const u = (a+n-shift)%n, v = (b+n-shift)%n;
      const d = depth(a,b), e = depth(u,v);
      const [ans,reads] = d<=e ? difference(plans[0],a,b) : difference(plans[1],u,v);
      assert.ok(Math.abs(ans-(x[b]-x[a]))<1e-9);
      assert.equal(reads, 2*Math.min(d,e)-1);
      assert.ok(reads<=bound);
      baseline = Math.max(baseline,2*d-1);
      pair = Math.max(pair,reads);
    }
    if (gap<=n/2) assert.equal(pair,bound);
    if ([1,6,21,1000].includes(gap)) console.log(n,gap,baseline,pair,bound);
  }
}

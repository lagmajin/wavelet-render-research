import { HAAR, D4, highPass, dwt1, idwt1, dwt2, idwt2, l2sq } from "../src/wavelets.mjs";

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function noise(n, seed) {
  const r = rng(seed);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = r() * 2 - 1;
  return x;
}

function maxDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

let failed = 0;
function check(name, ok, detail = "") {
  if (!ok) {
    failed++;
    console.error(`FAIL ${name} ${detail}`);
  } else {
    console.log(`ok   ${name}`);
  }
}

{
  const first = highPass(HAAR.h);
  const expected = first.slice();
  const input = noise(8, 123);
  const detail = dwt1(input, HAAR.h).d;
  first[0] = 123;
  const second = highPass(HAAR.h);
  check("highPass returns independent arrays", first !== second && maxDiff(second, expected) === 0);
  check("mutating highPass cannot alter transforms", maxDiff(dwt1(input, HAAR.h).d, detail) === 0);
}

for (const bank of [HAAR, D4]) {
  for (const N of [8, 16, 64, 128]) {
    const x = noise(N, 11 + N);
    const { a, d } = dwt1(x, bank.h);
    const y = idwt1(a, d, bank.h);
    check(`${bank.name}: 1D perfect reconstruction N=${N}`, maxDiff(x, y) < 1e-12, maxDiff(x, y));
    check(
      `${bank.name}: 1D energy conservation N=${N}`,
      Math.abs(l2sq(x) - (l2sq(a) + l2sq(d))) < 1e-12,
      Math.abs(l2sq(x) - (l2sq(a) + l2sq(d))),
    );
  }
  for (const N of [8, 16, 32, 64]) {
    const img = noise(N * N, 7 + N);
    const levels = Math.log2(N) - 1;
    const c = dwt2(img, N, levels, bank.h);
    const y = idwt2(c, N, levels, bank.h);
    check(`${bank.name}: 2D perfect reconstruction N=${N}`, maxDiff(img, y) < 1e-11, maxDiff(img, y));
    check(
      `${bank.name}: 2D energy conservation N=${N}`,
      Math.abs(l2sq(img) - l2sq(c)) < 1e-11,
      Math.abs(l2sq(img) - l2sq(c)),
    );
  }
}

if (failed > 0) {
  console.error(`\n${failed} check(s) failed`);
  process.exit(1);
}
console.log("\nall wavelet checks passed");

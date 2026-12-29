import { dwt1, HAAR } from "./wavelets.mjs";

export function pyramid(x) {
  const levels = [];
  while (x.length > 1) {
    const { a, d } = dwt1(x, HAAR.h);
    levels.push(d);
    x = a;
  }
  return { levels, dc: x[0] };
}

export function sumRange({ levels, dc }, l, r) {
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

// Sum with multiplicity. Integer endpoints satisfy 0 <= l <= r <= N.
export function sumRanges({ levels, dc }, ranges) {
  const events = new Map();
  let length = 0;
  for (const [l, r] of ranges) {
    events.set(l, (events.get(l) ?? 0) - 1);
    events.set(r, (events.get(r) ?? 0) + 1);
    length += r - l;
  }
  for (const [t, weight] of events) if (!weight) events.delete(t);
  if (!length) return [0, 0];
  let sum = length * dc / Math.sqrt(2 ** levels.length);
  let reads = Number(length > 0);
  let width = 1;
  for (const details of levels) {
    width *= 2;
    const weights = new Map();
    for (const [t, sign] of events) {
      const u = t % width;
      if (!u) continue;
      const index = Math.floor(t / width);
      weights.set(index, (weights.get(index) ?? 0) + sign * Math.min(u, width - u));
    }
    for (const [i, weight] of weights) {
      if (!weight) continue;
      sum += details[i] * weight / Math.sqrt(width);
      reads++;
    }
  }
  return [sum, reads];
}

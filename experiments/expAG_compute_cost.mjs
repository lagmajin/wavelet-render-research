// Experiment AG -- downstream 2D wavelet pipeline compute cost.
//
// Issue #20 frames downstream optimization as compute / quality / storage.
// expZ/AA-AE/AD cover sparse-approximation and thresholding QUALITY, expAE
// denoise, and expAF a storage/quality quantization proxy; none time what the
// shared 2D wavelet primitives and selection/quantization passes cost at the
// experiment scale. This is a focused, indicative micro-benchmark of the
// memory-bound stages those committed modules use (Haar/D4, N=256, levels=6).
//
// Read-only: deterministic FIELDS inputs, no RNG, no file writes. Timing is
// wall-clock mean over repeated calls after warmup; JS JIT/GC and machine load
// add noise, so treat absolute ms as indicative (same caveat as expX reconMs
// and expP kernel timings), not a rigorous benchmark. Reproduce:
//   node experiments/expAG_compute_cost.mjs

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

const N = 256;
const LEVELS = 6;
const FRAC = 0.1;
const REPS = 30;
const WARM = 3;

const f2 = (v) => Number(v).toFixed(2);

function buildImg(f) {
  const img = new Float64Array(N * N);
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
  }
  return img;
}

// expZ/AD/AB-style global top-K selection: sort by |c|, keep the largest.
function selectTopK(coefs, frac) {
  const P = coefs.length;
  const sorted = [...coefs].sort((a, b) => Math.abs(b) - Math.abs(a));
  const K = Math.max(1, Math.floor(P * frac));
  const thr = Math.abs(sorted[K - 1]);
  const s = new Float64Array(P);
  for (let i = 0; i < P; i++) if (Math.abs(coefs[i]) >= thr) s[i] = coefs[i];
  return s;
}

// Representative scalar quantize/dequant memory pass (expAF's per-level step
// bookkeeping is minor and has the same dominant per-coefficient loop; PSNR
// correctness is expAF's scope, this only times the arithmetic/memory cost).
function quantizePass(sel) {
  const P = sel.length;
  let mx = 0;
  for (let i = 0; i < P; i++) {
    const a = Math.abs(sel[i]);
    if (a > mx) mx = a;
  }
  const bits = 4;
  const L = 2 ** bits;
  const delta = (2 * mx) / L;
  const q = new Float64Array(P);
  const qmax = L / 2 - 1;
  for (let i = 0; i < P; i++) {
    const v = sel[i];
    if (v === 0 || delta === 0) continue;
    let idx = Math.round(v / delta);
    if (idx > qmax) idx = qmax;
    if (idx < -L / 2) idx = -L / 2;
    q[i] = idx * delta;
  }
  return q;
}

// Batch mean ms over REPS timed calls after WARM untimed calls, matching the
// performance.now()/reps style used by expX.
function timeMean(fn) {
  for (let w = 0; w < WARM; w++) fn();
  const t0 = performance.now();
  for (let i = 0; i < REPS; i++) fn();
  return (performance.now() - t0) / REPS;
}

export function runExpAG() {
  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = buildImg(f);
    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, LEVELS, bank.h);
      const sel = selectTopK(coefs, FRAC);

      const fwdMs = timeMean(() => dwt2(img, N, LEVELS, bank.h));
      const invMs = timeMean(() => idwt2(coefs, N, LEVELS, bank.h));
      const selectMs = timeMean(() => selectTopK(coefs, FRAC));
      const quantMs = timeMean(() => quantizePass(sel));

      // End-to-end totals as sums of the measured stage means (indicative;
      // intermediate allocations are already inside each stage timing).
      const sparseTotalMs = fwdMs + selectMs + invMs;
      const quantTotalMs = fwdMs + selectMs + quantMs + invMs;

      rows.push({
        field: fname,
        bank: bname,
        N,
        levels: LEVELS,
        reps: REPS,
        fwdMs,
        invMs,
        selectMs,
        quantMs,
        sparseTotalMs,
        quantTotalMs,
      });
    }
  }
  return { N, levels: LEVELS, frac: FRAC, reps: REPS, warm: WARM, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAG();
  console.log("$ node experiments/expAG_compute_cost.mjs   (read-only compute-cost micro-benchmark; no file writes)");
  console.log("# Downstream 2D wavelet pipeline compute cost (issue #20 compute leg; N=" + r.N + " levels=" + r.levels + ", mean ms over " + r.reps + " calls after " + r.warm + " warmup).");
  console.log("# Indicative only: JS JIT/GC/load add noise (like expX reconMs / expP). Stages: fwd DWT, inv IDWT, select=sort+topK mask, quant=representative scalar quant/dequant pass.");
  console.log("field bank fwd_ms inv_ms select_ms quant_ms sparse_e2e_ms quant_e2e_ms");
  for (const x of r.rows) {
    console.log(
      `${x.field} ${x.bank} ` +
      `fwd=${f2(x.fwdMs)} inv=${f2(x.invMs)} sel=${f2(x.selectMs)} quant=${f2(x.quantMs)} ` +
      `sparseE2E=${f2(x.sparseTotalMs)} quantE2E=${f2(x.quantTotalMs)}`
    );
  }
  console.log("# expAG done. sparse_e2e ~= fwd+select+inv; quant_e2e adds the quant/dequant pass. D4 uses a longer filter than Haar.");
}

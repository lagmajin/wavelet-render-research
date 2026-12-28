// Experiment AF -- subband-adaptive wavelet coefficient quantization and the
// storage/quality tradeoff (issue #20 downstream compute/quality/storage line,
// issue #15 cross-method comparison).
//
// Why per-subband: a single global uniform step over the whole DWT coefficient
// range is dominated by the large DC/coarsest coefficients, so the step is far
// too coarse for the many smaller detail coefficients and the dead zone
// zeroes almost all of them (a discarded global-range scratch probe showed
// nonzero quantized counts collapsing to ~14-56 even at 4/2 bits, with PSNR
// independent of keep fraction). Wavelet detail subbands at a given scale and
// orientation have a much more homogeneous magnitude, so this module uses a
// separate dead-zone uniform quantizer per detail subband, with its own step
// derived from that subband's max |c|. The coarsest LL approximation block is
// kept lossless (its few coefficients carry the energy outliers).
//
// Scope / caveats: this is an indicative fixed-rate proxy, not a real
// JPEG2000/entropy codec. Storage is a raw sparse format = one significance
// bitmap over the grid + b-bit indices for nonzero dequantized values + one
// float32 step per detail subband + lossless LL; there is no arithmetic /
// Huffman coding and no coordinate/tree coding beyond the bitmap. The point is
// the PSNR-vs-bpp behavior of subband-adaptive scalar quantization.
//
// Deterministic, no RNG, no file writes. Self-prints when run directly.
// Reproduce: node experiments/expAF_subband_quant.mjs

import { HAAR, D4, dwt2, idwt2 } from "../src/wavelets.mjs";
import { FIELDS } from "../src/fields.mjs";

const f2 = (v) => Number(v).toFixed(2);
const f3 = (v) => Number(v).toExponential(3);

// Indices of the three detail blocks at dyadic decomposition level `lev`
// (0 = finest), matching the layout used by expAC. The LL approximation is the
// top-left (N >> levels)^2 block. Flat row-major index r*N+c into the N*N DWT.
function detailIndicesAtLevel(N, lev) {
  const M = N >> lev;
  const half = M >> 1;
  const idx = [];
  for (let r = half; r < M; r++) for (let c = 0; c < half; c++) idx.push(r * N + c);
  for (let r = 0; r < half; r++) for (let c = half; c < M; c++) idx.push(r * N + c);
  for (let r = half; r < M; r++) for (let c = half; c < M; c++) idx.push(r * N + c);
  return idx;
}

export function runExpAF({ N = 256, levels = 6, bitsList = [8, 4, 2] } = {}) {
  const P = N * N;
  const dcSize = N >> levels;
  const detailLevels = [];
  let detailCount = 0;
  for (let lev = 0; lev < levels; lev++) {
    const idx = detailIndicesAtLevel(N, lev);
    detailLevels.push(idx);
    detailCount += idx.length;
  }

  const rows = [];
  for (const [fname, f] of Object.entries(FIELDS)) {
    const img = new Float64Array(P);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) img[r * N + c] = f.fn((c + 0.5) / N, (r + 0.5) / N);
    }
    let en = 0;
    for (let i = 0; i < P; i++) en += img[i] * img[i];

    for (const [bname, bank] of [["haar", HAAR], ["d4", D4]]) {
      const coefs = dwt2(img, N, levels, bank.h);

      // Per-subband maxAbs from the unquantized coefficients.
      const subMax = detailLevels.map((idx) => {
        let m = 0;
        for (const i of idx) {
          const a = Math.abs(coefs[i]);
          if (a > m) m = a;
        }
        return m;
      });

      for (const bits of bitsList) {
        const L = 2 ** bits; // reconstruction levels over [-maxAbs, maxAbs]
        const q = new Float64Array(coefs); // copy; LL/non-detail stay lossless float
        let nzQ = 0;
        let sideBits = 0;
        for (let s = 0; s < detailLevels.length; s++) {
          const idx = detailLevels[s];
          const maxAbs = subMax[s];
          sideBits += 32; // one float32 step per detail subband (3 orientations/level)
          if (!(maxAbs > 0)) continue;
          const delta = (2 * maxAbs) / L; // dead-zone uniform step (threshold ~delta/2)
          for (const i of idx) {
            const v = coefs[i];
            let qi = Math.round(v / delta);
            const qmax = L / 2 - 1;
            if (qi > qmax) qi = qmax;
            if (qi < -L / 2) qi = -L / 2;
            const dq = qi * delta;
            q[i] = dq;
            if (dq !== 0) nzQ++;
          }
        }

        const recon = idwt2(q, N, levels, bank.h);
        let err = 0;
        for (let i = 0; i < P; i++) err += (recon[i] - img[i]) ** 2;
        const psnr = 10 * Math.log10(en / err);

        // Crude fixed-rate raw-sparse storage proxy (bits):
        //  - 1 significance bitmap over the whole grid (positions; zero detail via mask)
        //  - b bits per nonzero dequantized detail index
        //  - float32 step side-info per detail subband
        //  - lossless float LL approximation block
        const llCount = dcSize * dcSize;
        const mapBits = P;
        const valueBits = nzQ * bits;
        const llBits = llCount * 32;
        const totalBits = mapBits + valueBits + sideBits + llBits;
        const bpp = totalBits / P;

        rows.push({
          field: fname,
          bank: bname,
          levels,
          bits,
          psnr,
          nzQ,
          detailCount,
          bpp,
          mapBits,
          valueBits,
          sideBits,
          llBits,
          maxStep: Math.max(...subMax),
        });
      }
    }
  }
  return { N, levels, bitsList, dcSize, detailCount, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAF();
  console.log("$ node experiments/expAF_subband_quant.mjs   (read-only; deterministic; no file writes)");
  console.log("# Per-subband dead-zone uniform scalar quantization of top detail subbands; LL lossless.");
  console.log("# Storage proxy = 1b significance mask + b-bit nonzero indices + float32 steps + float LL;");
  console.log("# indicative raw sparse format, NOT an entropy/JPEG2000 codec. N=" + r.N + " levels=" + r.levels + " fields=scene/smooth/checker banks=haar/d4.");
  for (const x of r.rows) {
    console.log(
      `${x.field} ${x.bank} bits=${x.bits} psnr=${f2(x.psnr)} nzQ=${x.nzQ}/${x.detailCount} ` +
      `bpp=${x.bpp.toFixed(3)} (map=${x.mapBits} val=${x.valueBits} side=${x.sideBits} ll=${x.llBits}; maxSubMax=${f3(x.maxStep)})`
    );
  }
  console.log("# expAF done. Higher bits -> finer per-subband steps -> higher PSNR and bpp; nzQ is the dead-zone survivor count.");
}

// Experiment AJ -- MC-noise-level robustness of G-buffer-guided wavelet
// reconstruction (companion to expAI).
//
// expAI showed the guided joint/cross shrinkage at one Monte-Carlo noise
// level (sigma=0.08). Real ray-tracing MC noise is heteroscedastic: it is
// small at high samples-per-pixel and large in dark/under-sampled regions.
// This sweeps sigma and, for each level, compares noisy input, radiance-only
// VisuShrink, correct albedo-guide protection, and the N/4-shifted wrong-guide
// ablation. runExpAI uses a fixed LCG seed, so the underlying noise shape is
// the same across sigma (an amplitude-only, paired sweep) -- reducing RNG
// variance in the comparison.
//
// Read-only, deterministic, no file writes. Self-prints when run directly.
// Reproduce: node experiments/expAJ_guided_noise.mjs

import { runExpAI } from "./expAI_guided_recon.mjs";

const f2 = (v) => Number(v).toFixed(2);
const SIGMAS = [0.02, 0.04, 0.08, 0.12, 0.16];

export function runExpAJ({ sigmas = SIGMAS } = {}) {
  const rows = [];
  for (const sigma of sigmas) {
    const r = runExpAI({ sigma }); // N/levels/seed default; same noise shape, scaled amplitude
    for (const x of r.rows) rows.push(x);
  }
  return { sigmas, rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const { rows } = runExpAJ();
  console.log("$ node experiments/expAJ_guided_noise.mjs   (read-only; deterministic; no file writes)");
  console.log("# MC-noise amplitude sweep for expAI guided reconstruction; fixed LCG seed -> paired noise shape across sigma.");
  console.log("# G-buffer/albedo guide is noise-free (available regardless of MC samples); wrong = N/4 shifted misaligned guide ablation.");
  console.log("# N=256 levels=6 banks=haar/d4. PSNR dB vs clean R. dGRad=guided-radianceOnly, dGWrong=guided-wrongGuide.");
  console.log("sigma bank noisy radOnly guided wrong dGRad dGWrong prot");
  for (const x of rows) {
    console.log(
      `sig=${x.sigma.toFixed(3)} ${x.bank} noisy=${f2(x.noisyPsnr)} rad=${f2(x.radianceOnlyPsnr)} ` +
      `guide=${f2(x.guidedPsnr)} wrong=${f2(x.guidedWrongPsnr)} ` +
      `dGRad=${f2(x.guidedPsnr - x.radianceOnlyPsnr)} dGWrong=${f2(x.guidedPsnr - x.guidedWrongPsnr)} ` +
      `prot=${x.protectedCoefs}`
    );
  }
  console.log("# expAJ done. Correct-guide edge protection vs VisuShrink across MC noise levels; misaligned guide shows alignment value.");
}

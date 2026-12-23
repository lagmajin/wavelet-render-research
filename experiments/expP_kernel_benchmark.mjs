// Experiment P -- Wavelet GPU Kernel (CPU baseline).
//
// Times the single-level forward 2D Haar/D4 transform on the CPU so it can be
// compared with the CUDA kernel in gpu/haar_gpu.cu (which does the same one
// level on an N x N float32 array). The CUDA numbers require a GPU toolchain
// and are recorded separately in results/gpu_benchmark.txt.

import { HAAR, D4, dwt2 } from "../src/wavelets.mjs";

export function runExpP({ sizes = [512, 1024, 2048, 4096], repeats = 3 } = {}) {
  const rows = [];
  for (const N of sizes) {
    const img = new Float64Array(N * N);
    for (let i = 0; i < img.length; i++) img[i] = Math.sin(i * 0.0013) * 0.5 + 0.5;
    for (const [bankName, bank] of [["haar", HAAR], ["d4", D4]]) {
      dwt2(img, N, 1, bank.h); // warm-up
      const t0 = performance.now();
      for (let r = 0; r < repeats; r++) dwt2(img, N, 1, bank.h);
      const ms = (performance.now() - t0) / repeats;
      rows.push({ N, bank: bankName, levels: 1, ms, nsPerElement: (ms * 1e6) / (N * N) });
    }
  }
  return { sizes, repeats, rows };
}

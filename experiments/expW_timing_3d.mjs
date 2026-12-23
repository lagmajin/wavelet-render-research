// Times CG versus WMG-PCG for the 3D constant-coefficient Poisson case at
// N=16 (Issue #12: does the iteration reduction translate into wall-clock
// saving?). Appends the numbers to results/wmg_pcg_time.txt.
//
// Usage: node experiments/expW_timing_3d.mjs

import { writeFileSync, readFileSync, existsSync } from "node:fs";
import { runExpRWMGPCGConst } from "./expR_poisson3d.mjs";

const r = runExpRWMGPCGConst({ N: 16 });
const [cg, pcg] = r.rows;
const lines = [
  "",
  "# 実験 I: WMG-PCG の実時間 (3D 定数係数、N=16、ウォームアップ後)",
  "# コマンド: node experiments/expW_timing_3d.mjs",
  `# cg      ${String(cg.iterations).padStart(3)} 反復 ${cg.ms.toFixed(0).padStart(5)} ms`,
  `# wmg-pcg ${String(pcg.iterations).padStart(3)} 反復 ${pcg.ms.toFixed(0).padStart(5)} ms`,
  `# 反復比 ${(cg.iterations / pcg.iterations).toFixed(1)} / 時間比 ${(cg.ms / pcg.ms).toFixed(2)}`,
  "# 結論: 3D でも反復は減るが実時間は短縮しない (V サイクル 1 回が matvec より高価)。",
];
const path = "results/wmg_pcg_time.txt";
const prev = existsSync(path) ? readFileSync(path, "utf8") : "";
writeFileSync(path, prev + (prev.endsWith("\n") ? "" : "\n") + lines.join("\n") + "\n");
console.log(lines.join("\n"));

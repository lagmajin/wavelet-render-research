// Experiment X companion -- illuminant white-point / chromaticity / illuminance
// preservation under SPD wavelet compression (issue #21 verification plan).
//
// expX (expX_led_spd.mjs) reports unseen-patch DeltaE00, but the issue also asks
// to report the light source's own white separately from the colours of the
// illuminated objects: record chromaticity xy and illuminance Y, use a common
// reference white (the perfect diffuser under the ORIGINAL SPD), and report
// negatives / peak. runExpX already computes whiteDx/whiteDy/whiteDxy and
// relYError per (SPD, method, K); this lightweight companion reuses runExpX
// (no SPD/Haar re-implementation) and tabulates those illuminant metrics next
// to the patch colour error at the practical operating points K=8/16/32.
//
// Read-only analysis of deterministic colour metrics; reps only affects the
// timing fields (not reported here), so a low reps value is fine. No file
// writes. Self-prints when run directly.
// Reproduce: node experiments/expX_whitepoint.mjs

import { runExpX } from "./expX_led_spd.mjs";

const f2 = (v) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(2) : "NA");
const f3 = (v) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(3) : "NA");
const f4 = (v) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(4) : "NA");

const KS = [8, 16, 32];
const METHODS = ["magnitude", "contribW", "contribP", "uniform"];
const SPDS = ["cool", "neutral", "warm", "violet", "laser"];

export function runExpXWhitepoint({ reps = 3 } = {}) {
  const r = runExpX({ reps });
  const rows = r.rows.filter((x) => x.method !== "original" && KS.includes(x.K));
  const find = (spd, k, m) =>
    rows.find((x) => x.spd === spd && x.K === k && x.method === m);

  const lines = [];
  lines.push("$ node experiments/expX_whitepoint.mjs   (read-only; deterministic colour metrics; low-reps timing ignored)");
  lines.push("# Illuminant white preservation vs unseen-patch colour error (issue #21).");
  lines.push("# Reference white = perfect diffuser under the ORIGINAL SPD; xy/Y from XYZ. whiteDxy=chromaticity shift, dY%=illuminance error, dEmax=patch DeltaE00, peak=blue peak ratio, neg=negative coef count.");
  lines.push("# K in [8,16,32]; methods: magnitude |c|, contribW white-Lab impact, contribP train-patch impact, uniform samples+linear interp.");
  lines.push("spd K method whiteDxy dYpct dEmax bluePeak neg");

  for (const spd of SPDS) {
    for (const k of KS) {
      for (const m of METHODS) {
        const x = find(spd, k, m);
        if (!x) {
          lines.push(`${spd} K=${k} ${m} NA NA NA NA NA`);
          continue;
        }
        lines.push(
          `${spd} K=${k} ${m} ` +
          `${f4(x.whiteDxy)} ${f2(x.relYError * 100)} ${f2(x.dEmax)} ${f3(x.bluePeakRatio)} ${x.negCount}`
        );
      }
    }
  }

  // Aggregate means over the reported SPD x K=8/16/32 grid, per method.
  lines.push("");
  lines.push("# Mean over all SPD and K=8/16/32:");
  lines.push("method meanWhiteDxy meanAbsDYpct meanDEmax");
  const agg = METHODS.map((m) => {
    const mr = rows.filter((x) => x.method === m);
    const mean = (sel) => (mr.length ? mr.reduce((a, x) => a + sel(x), 0) / mr.length : NaN);
    return {
      method: m,
      n: mr.length,
      white: mean((x) => x.whiteDxy),
      absY: mean((x) => Math.abs(x.relYError * 100)),
      de: mean((x) => x.dEmax),
    };
  });
  for (const a of agg) {
    lines.push(`${a.method} ${f4(a.white)} ${f2(a.absY)} ${f2(a.de)}   (n=${a.n})`);
  }
  const bestWhite = [...agg].sort((a, b) => a.white - b.white)[0];
  const bestColor = [...agg].sort((a, b) => a.de - b.de)[0];
  lines.push("");
  lines.push(`# Smallest mean white chromaticity shift: ${bestWhite.method} (dxy=${f4(bestWhite.white)}).`);
  lines.push(`# Smallest mean patch max DeltaE00: ${bestColor.method} (dEmax=${f2(bestColor.de)}).`);
  lines.push("# White-point/illuminance error and patch colour error need not rank methods the same: contribution selection targets Lab colour impact, while uniform sampling can miss narrow peaks (see laser rows / expX.json).");

  return { text: lines.join("\n") + "\n", rows, agg };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const { text } = runExpXWhitepoint();
  process.stdout.write(text);
}

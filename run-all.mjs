import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { lineChart } from "./src/svgplot.mjs";
import { writePGM } from "./src/io.mjs";
import { runExpA } from "./experiments/expA_nonlinear_approximation.mjs";
import { runExpB3D, runExpB3DBaseSweep, runExpB3DSplitSweep, runExpB3DSelector, runExpB3DProbeSelector } from "./experiments/expB3d_adaptive_sampling.mjs";
import { runExpB, runExpBDP, runExpBNeighbor, runExpBBaseLevel, runExpBFinestBase, adaptiveSampleImage, groundTruthImage } from "./experiments/expB_adaptive_sampling.mjs";
import { runExpC } from "./experiments/expC_control_variate.mjs";
import { runExpD } from "./experiments/expD_shrinkage.mjs";
import { runExpE } from "./experiments/expE_scale_decay.mjs";
import { runExpF, runExpFShear, runExpFAngularRank, runExpFOccluded, runExpFMultilayer, runExpFLayerWise } from "./experiments/expF_lightfield_4d.mjs";
import { runExpG } from "./experiments/expG_integral_skipping.mjs";
import { runExpH } from "./experiments/expH_residual_rendering.mjs";
import { runExpI, runExpIVC, runExpIOmega, runExpIContrast, runExpIWMG, runExpIWMGPCG } from "./experiments/expI_wavelet_multigrid.mjs";
import { runExpJ, runExpJSNR } from "./experiments/expJ_weighted_integral.mjs";
import { runExpK, runExpKTime, runExpKTimeBound, runExpKTimeMargin } from "./experiments/expK_visibility.mjs";
import { runExpKSoft, runExpKSoft3D, runExpKPairs } from "./experiments/expK2_soft_visibility.mjs";
import { runExpL, runExpLRD, runExpLAdaptive, runExpLAdaptiveFB, runExpLSchemes, runExpLLocalized } from "./experiments/expL_transport.mjs";
import { runExpM } from "./experiments/expM_temporal_coherence.mjs";
import { runExpN } from "./experiments/expN_low_rank.mjs";
import { runExpO } from "./experiments/expO_coefficient_is.mjs";
import { runExpP } from "./experiments/expP_kernel_benchmark.mjs";
import { runExpQ, runExpQEstimators } from "./experiments/expQ_temporal_weighted.mjs";
import { runExpR, runExpRLine, runExpRSemi, runExpRSemiGalerkin, runExpRSemiGalerkinExact, runExpRSemiGalerkinY, runExpRVarCoeff, runExpRSemiVCX } from "./experiments/expR_poisson3d.mjs";
import { runExpS, runExpSTemporalRank, runExpSLowRankCoding } from "./experiments/expS_spatiotemporal.mjs";
import { runExpT, runExpTExact } from "./experiments/expT_semicoarsening_2d.mjs";
import { runExpU } from "./experiments/expU_volumetric_visibility.mjs";
import { runExpW } from "./experiments/expW_packet_best_basis.mjs";
import { runExpW4D } from "./experiments/expW2_packet_4d.mjs";
import { runExpX } from "./experiments/expX_led_spd.mjs";

const OUT = "results";
mkdirSync(OUT, { recursive: true });

const t0 = performance.now();
console.log("exp A: nonlinear approximation ...");
const A = runExpA();
console.log("exp B: adaptive sampling ...");
const B = runExpB();
console.log("exp B: exact DP partition ...");
const BDP = runExpBDP();
console.log("exp B: one-sample variance prediction ...");
const BN = runExpBNeighbor({ budgets: [256, 512, 1024, 2048, 4096, 8192], fieldNames: ["scene", "smooth", "checker"] });
console.log("exp B: base level ...");
const BL = runExpBBaseLevel();
console.log("exp B: finest affordable base ...");
const BF = runExpBFinestBase();
console.log("exp B3D: octree adaptive sampling ...");
const B3D = runExpB3D();
console.log("exp B3D: base sample sweep ...");
const B3DS = runExpB3DBaseSweep();
console.log("exp B3D: base/split sweep ...");
const B3DSS = runExpB3DSplitSweep();
console.log("exp B3D: probe selector ...");
const B3DSelector = runExpB3DSelector();
console.log("exp B3D: scale-invariant probe selector ...");
const B3DProbe = runExpB3DProbeSelector();
console.log("exp C: control variates ...");
const C = runExpC();
console.log("exp D: wavelet shrinkage ...");
const D = runExpD();
console.log("exp E: scale energy decay ...");
const E = runExpE();
console.log("exp F: 4D light field ...");
const F = runExpF();
const FS = runExpFShear();
console.log("exp F: angular rank ...");
const FAR = runExpFAngularRank();
console.log("exp F: occluded light field ...");
const FO = runExpFOccluded();
console.log("exp F: multilayer light field ...");
const FML = runExpFMultilayer();
console.log("exp F: layer-wise alignment ...");
const FLW = runExpFLayerWise();
console.log("exp G: integral skipping ...");
const G = runExpG();
console.log("exp H: residual rendering ...");
const H = runExpH();
console.log("exp I: wavelet multigrid ...");
const I = runExpI();
const IVC = runExpIVC();
console.log("exp I: omega sweep ...");
const IO = runExpIOmega();
console.log("exp I: contrast sweep ...");
const IC = runExpIContrast();
console.log("exp I: wavelet-coarse-space multigrid ...");
const IWMG = [runExpIWMG({ full: false }), runExpIWMG({ full: true })];
console.log("exp I: WMG-PCG scaling ...");
const IWPCG = [32, 64, 128, 256].map((N) => runExpIWMGPCG({ N }));
console.log("exp J: weighted integral ...");
const J = runExpJ();
const JSNR = runExpJSNR();
console.log("exp P: kernel benchmark (CPU baseline) ...");
const P = runExpP();
console.log("exp Q: temporal weighted integral ...");
const Q = { ...runExpQ(), estimators: runExpQEstimators() };
console.log("exp R: 3D Poisson ...");
const R = runExpR();
console.log("exp U: volumetric visibility ...");
const U = runExpU();
console.log("exp W: packet best basis ...");
const W = runExpW();
console.log("exp W: packet best basis 4D ...");
const W4 = runExpW4D();
const UA = runExpU({ mode: "adaptive" });
const RLine = runExpRLine();
console.log("exp R: semicoarsening ...");
const RSemi = runExpRSemi();
console.log("exp R: Galerkin semicoarsening ...");
const RSemiG = runExpRSemiGalerkin();
console.log("exp R: Galerkin semicoarsening with exact diagonal ...");
const RSemiE = runExpRSemiGalerkinExact();
console.log("exp R: y-only semicoarsening ...");
const RSemiY = runExpRSemiGalerkinY();
console.log("exp R: 3D variable coefficient ...");
const RVC = runExpRVarCoeff();
console.log("exp R: x-only semicoarsening");
const RVCX = [runExpRSemiVCX({ strong: "x" }), runExpRSemiVCX({ strong: "yz" })];
console.log("exp S: spatio-temporal transform ...");
const Sres = runExpS();
console.log("exp S: temporal rank ...");
const STR = [0, 1].map((shear) => ({ shear, ...runExpSTemporalRank({ shear }) }));
console.log("exp S: temporal low-rank coding ...");
const SLR = [0, 1].map((shear) => ({ shear, ...runExpSLowRankCoding({ shear }) }));
console.log("exp T: 2D semicoarsening cross-check ...");
const Tres = runExpT();
console.log("exp T: exact rho at N=8 ...");
const T8 = runExpT({ N: 8, cycles: 200 });
const TE8 = T8.rows.map((r) => ({ mode: r.mode, smoother: r.smoother, power: r.rho, exact: runExpTExact({ N: 8, mode: r.mode, smoother: r.smoother }).rhoTrue }));
const T16 = runExpT({ N: 16, cycles: 200 });
const TE16 = [{ mode: "both", smoother: "point", power: T16.rows.find((r) => r.mode === "both" && r.smoother === "point").rho, exact: runExpTExact({ N: 16, mode: "both", smoother: "point" }).rhoTrue }];
// Optional GPU numbers recorded by gpu/haar_gpu.exe (requires a CUDA machine).
let gpuRows = [];
try {
  const text = readFileSync(`${OUT}/gpu_benchmark.txt`, "utf8");
  gpuRows = text
    .split(/\r?\n/)
    .map((line) => {
      const m = line.match(/^N=(\d+)\s+naive_ms=([\d.]+)\s+fused_ms=([\d.]+)\s+d4_ms=([\d.]+)\s+vec4_ms=([\d.]+)\s+vec4io_ms=([\d.]+)\s+shared_ms=([\d.]+)\s+multi_ms=([\d.]+)\s+multipp_ms=([\d.]+)\s+multippv_ms=([\d.]+)\s+multippd4_ms=([\d.]+)\s+vec4io_GBps=\s*([\d.]+)/);
      return m
        ? {
            N: Number(m[1]),
            naive: Number(m[2]),
            fused: Number(m[3]),
            d4: Number(m[4]),
            vec4: Number(m[5]),
            vec4io: Number(m[6]),
            shared: Number(m[7]),
            multi: Number(m[8]),
            multipp: Number(m[9]),
            multippv: Number(m[10]),
            multippd4: Number(m[11]),
            gb: Number(m[12]),
          }
        : null;
    })
    .filter(Boolean);
} catch {
  gpuRows = [];
}
console.log("exp K: visibility ...");
const K = runExpK();
console.log("exp K: soft shadows ...");
const KS = runExpKSoft();
console.log("exp K: 3D occluders ...");
const KS3 = runExpKSoft3D();
console.log("exp K: tighter pair bound ...");
const KP = runExpKPairs();
console.log("exp K: temporal visibility ...");
const KT = runExpKTime();
console.log("exp K: temporal bound ...");
const KTB = runExpKTimeBound();
console.log("exp K: motion-predicted mask ...");
const KTM = runExpKTimeMargin();
const KTM2 = [Infinity, 4, 2].map((k) => {
  const r = runExpKTimeMargin({ rebuildEvery: k });
  const tail = r.rows.slice(1);
  return {
    interval: k,
    meanVisits: tail.reduce((s, x) => s + x.visits, 0) / tail.length,
    meanGeometry: tail.reduce((s, x) => s + x.geometry, 0) / tail.length,
  };
});
console.log("exp L: wavelet transport ...");
const L = runExpL();
console.log("exp L: rate-distortion allocation ...");
const RD = runExpLRD();
console.log("exp L: scheme comparison ...");
const LS = runExpLSchemes();
console.log("exp L: localized content ...");
const LOC = runExpLLocalized({ fractions: [0.01, 0.05, 0.1, 0.25, 1.0] });
console.log("exp L: adaptive RD stopping ...");
const ARD = [0.1, 0.03, 0.01].map((eps) => runExpLAdaptive({ eps }));
console.log("exp L: error-feedback RD allocation ...");
const ARDFB = [0.1, 0.03, 0.01].map((eps) => runExpLAdaptiveFB({ eps }));
console.log("exp M: temporal coherence ...");
const M = runExpM();
console.log("exp N: low rank subbands ...");
const Nres = runExpN();
console.log("exp O: coefficient importance sampling ...");
const O = runExpO();
console.log("exp X: LED SPD wavelet compression ...");
const X = runExpX();

// ---------------------------------------------------------------- raw data
writeFileSync(`${OUT}/expA.json`, JSON.stringify(A, null, 2));
writeFileSync(`${OUT}/expB.json`, JSON.stringify(B, null, 2));
writeFileSync(`${OUT}/expB_dp.json`, JSON.stringify(BDP, null, 2));
writeFileSync(`${OUT}/expB_neighbor.json`, JSON.stringify(BN, null, 2));
for (const f of BN.fields) {
  writeFileSync(
    `${OUT}/figB_neighbor_${f.field}.svg`,
    lineChart({
      title: `B: one-sample quadtree with predicted variance -- ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: BN.modes.map((key, mi) => {
        const m = f.modes.find((x) => x.key === key);
        return {
          name: m.label,
          points: m.budgets.map((b, i) => [b, m.rmse[i]]),
          err: m.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][mi % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB_baselevel.json`, JSON.stringify(BL, null, 2));
for (const f of BL.fields) {
  writeFileSync(
    `${OUT}/figB_baselevel_${f.field}.svg`,
    lineChart({
      title: `B: base level of the one-sample quadtree -- ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: BL.configs.map((key, ci) => {
        const c = f.configs.find((x) => x.key === key);
        return {
          name: key,
          points: c.budgets.map((b, i) => [b, c.rmse[i]]),
          err: c.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][ci % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}
writeFileSync(`${OUT}/expB_finestbase.json`, JSON.stringify(BF, null, 2));
for (const f of BF.fields) {
  writeFileSync(
    `${OUT}/figB_finestbase_${f.field}.svg`,
    lineChart({
      title: `B: finest affordable base level -- ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: BF.configs.map((key, ci) => {
        const c = f.configs.find((x) => x.key === key);
        return {
          name: key,
          points: c.budgets.map((b, i) => [b, c.rmse[i]]),
          err: c.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][ci % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB3d.json`, JSON.stringify(B3D, null, 2));
for (const f of B3D.fields) {
  writeFileSync(
    `${OUT}/figB3d_${f.field}.svg`,
    lineChart({
      title: `B3D: octree adaptive sampling -- ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: B3D.configs.map((key, ci) => {
        const c = f.configs.find((x) => x.key === key);
        return {
          name: key,
          points: c.budgets.map((b, i) => [b, c.rmse[i]]),
          err: c.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][ci % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB3d_base_sweep.json`, JSON.stringify(B3DS, null, 2));
for (const f of B3DS.fields) {
  writeFileSync(
    `${OUT}/figB3d_base_${f.field}.svg`,
    lineChart({
      title: `B3D base sweep: ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: B3DS.configs.map((key, ci) => {
        const c = f.configs.find((x) => x.key === key);
        return {
          name: key,
          points: c.budgets.map((b, i) => [b, c.rmse[i]]),
          err: c.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][ci % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB3d_split_sweep.json`, JSON.stringify(B3DSS, null, 2));
for (const f of B3DSS.fields) {
  writeFileSync(
    `${OUT}/figB3d_split_${f.field}.svg`,
    lineChart({
      title: `B3D split sweep: ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: B3DSS.configs.map((key, ci) => {
        const c = f.configs.find((x) => x.key === key);
        return {
          name: key,
          points: c.budgets.map((b, i) => [b, c.rmse[i]]),
          err: c.std,
          color: ["#2563eb", "#16a34a", "#d97706", "#9333ea"][ci % 4],
        };
      }),
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB3d_selector.json`, JSON.stringify(B3DSelector, null, 2));
for (const f of B3DSelector.fields) {
  const fixed = (key) => f.configs.find((c) => c.key === key);
  writeFileSync(
    `${OUT}/figB3d_selector_${f.field}.svg`,
    lineChart({
      title: `B3D probe selector: ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: [
        {
          name: "selector",
          points: f.selector.map((s) => [s.budget, s.rmse]),
          color: "#dc2626",
        },
        {
          name: "oracle",
          points: f.selector.map((s) => [s.budget, s.oracle]),
          color: "#111827",
        },
        {
          name: "one-q50-s2",
          points: fixed("one-q50-s2").budgets.map((b, i) => [b, fixed("one-q50-s2").rmse[i]]),
          color: "#2563eb",
        },
        {
          name: "one-n8-q50-s2",
          points: fixed("one-n8-q50-s2").budgets.map((b, i) => [b, fixed("one-n8-q50-s2").rmse[i]]),
          color: "#16a34a",
        },
      ],
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expB3d_probe_selector.json`, JSON.stringify(B3DProbe, null, 2));
for (const f of B3DProbe.fields) {
  const fixed = (key) => f.configs.find((c) => c.key === key);
  writeFileSync(
    `${OUT}/figB3d_probe_${f.field}.svg`,
    lineChart({
      title: `B3D scale-invariant probe selector: ${f.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: [
        {
          name: "selector",
          points: f.selector.map((s) => [s.budget, s.rmse]),
          color: "#dc2626",
        },
        {
          name: "oracle",
          points: f.selector.map((s) => [s.budget, s.oracle]),
          color: "#111827",
        },
        {
          name: "one-n1-q50-s2-55",
          points: fixed("one-n1-q50-s2-55").budgets.map((b, i) => [b, fixed("one-n1-q50-s2-55").rmse[i]]),
          color: "#2563eb",
        },
        {
          name: "one-n1-q50-s4-55",
          points: fixed("one-n1-q50-s4-55").budgets.map((b, i) => [b, fixed("one-n1-q50-s4-55").rmse[i]]),
          color: "#16a34a",
        },
      ],
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(`${OUT}/expC.json`, JSON.stringify(C, null, 2));
writeFileSync(`${OUT}/expD.json`, JSON.stringify(D, null, 2));
writeFileSync(`${OUT}/expE.json`, JSON.stringify(E, null, 2));
writeFileSync(`${OUT}/expF.json`, JSON.stringify({ ...F, shear: FS, angularRank: FAR, occluded: FO, multilayer: FML, layerWise: FLW }, null, 2));
writeFileSync(`${OUT}/expG.json`, JSON.stringify(G, null, 2));
writeFileSync(`${OUT}/expH.json`, JSON.stringify(H, null, 2));
writeFileSync(`${OUT}/expI.json`, JSON.stringify({ ...I, variableCoefficient: IVC, omegaSweep: IO, contrastSweep: IC, wmg: IWMG, wmgPcg: IWPCG }, null, 2));
writeFileSync(`${OUT}/expJ.json`, JSON.stringify({ ...J, snr: JSNR }, null, 2));
writeFileSync(`${OUT}/expK.json`, JSON.stringify({ ...K, mask: undefined, softShadow: KS, softShadow3D: KS3, pairBound: KP, temporal: KT, temporalBound: KTB, temporalMargin: KTM, temporalRebuild: KTM2 }, null, 2));
writeFileSync(`${OUT}/expL.json`, JSON.stringify({ ...L, rateDistortion: RD, adaptiveRD: ARD, errorFeedbackRD: ARDFB, schemes: LS, localized: LOC }, null, 2));
writeFileSync(`${OUT}/expM.json`, JSON.stringify(M, null, 2));
writeFileSync(`${OUT}/expN.json`, JSON.stringify(Nres, null, 2));
writeFileSync(`${OUT}/expO.json`, JSON.stringify(O, null, 2));
writeFileSync(`${OUT}/expP.json`, JSON.stringify(P, null, 2));
writeFileSync(`${OUT}/expQ.json`, JSON.stringify(Q, null, 2));
writeFileSync(`${OUT}/expW.json`, JSON.stringify(W, null, 2));
writeFileSync(`${OUT}/expW4d.json`, JSON.stringify(W4, null, 2));
writeFileSync(`${OUT}/expX.json`, JSON.stringify(X, null, 2));
writeFileSync(`${OUT}/expU.json`, JSON.stringify({ fixed: U, adaptive: UA }, null, 2));
writeFileSync(`${OUT}/expR.json`, JSON.stringify({ ...R, lineSmoother: RLine, semicoarsening: RSemi, semicoarseningGalerkin: RSemiG, semicoarseningGalerkinExact: RSemiE, semicoarseningGalerkinY: RSemiY, variableCoefficient: RVC, semicoarseningX: RVCX }, null, 2));
writeFileSync(`${OUT}/expS.json`, JSON.stringify({ ...Sres, temporalRank: STR, temporalLowRankCoding: SLR }, null, 2));
writeFileSync(`${OUT}/expT.json`, JSON.stringify(Tres, null, 2));

// ---------------------------------------------------------------- figures
const fieldColors = { scene: "#2563eb", smooth: "#16a34a", checker: "#dc2626" };
const bankDash = { haar: "", d4: "6 4" };

const seriesA = [];
for (const field of ["scene", "smooth", "checker"]) {
  for (const bank of ["haar", "d4"]) {
    const pts = A.rows.filter((r) => r.field === field && r.bank === bank).map((r) => [r.keep, r.relError]);
    seriesA.push({
      name: `${field} / ${bank}`,
      points: pts,
      color: fieldColors[field],
      dash: bankDash[bank],
    });
  }
}
writeFileSync(
  `${OUT}/figA_nonlinear_approximation.svg`,
  lineChart({
    title: "A: best-M-term wavelet approximation of radiance fields",
    xLabel: "kept detail coefficients M",
    yLabel: "relative L2 error",
    logX: true,
    logY: true,
    series: seriesA,
    width: 780,
    height: 480,
  }),
);

for (const b of B) {
  writeFileSync(
    `${OUT}/figB_${b.field}.svg`,
    lineChart({
      title: `B: adaptive vs uniform sampling -- ${b.label}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: [
        {
          name: "wavelet-adaptive",
          points: b.budgets.map((n, i) => [n, b.adaptive[i].mean]),
          err: b.adaptive.map((e) => e.std),
          color: "#2563eb",
        },
        {
          name: "uniform, pixel level",
          points: b.budgets.map((n, i) => [n, b.uniformPixel[i]]),
          color: "#dc2626",
        },
        {
          name: "best uniform level",
          points: b.budgets.map((n, i) => [n, b.uniformBest[i]]),
          color: "#16a34a",
        },
      ],
      width: 760,
      height: 470,
    }),
  );
}

writeFileSync(
  `${OUT}/figC_control_variates.svg`,
  lineChart({
    title: "C: multiresolution control variate variance ratios",
    xLabel: "coarse level j (blocks = 4^j)",
    yLabel: "Var(CV) / Var(plain MC)",
    logY: true,
    series: [
      {
        name: "exact control (measured)",
        points: C.levels.map((l) => [l, C.varRatioExact[l]]),
        color: "#2563eb",
      },
      {
        name: "exact control, theory (1-rho^2)(N0+N)/N",
        points: C.levels.map((l) => [l, (1 - C.rho2Exact[l]) * ((C.N0 + C.N) / C.N)]),
        color: "#93c5fd",
        dash: "5 4",
      },
      {
        name: "estimated control (measured)",
        points: C.levels.map((l) => [l, C.varRatioEstimated[l]]),
        color: "#dc2626",
      },
    ],
    width: 740,
    height: 450,
  }),
);

// Experiment D: shrinkage curves per bank.
for (const bank of ["haar", "d4"]) {
  const rows = D.rows.filter((r) => r.bank === bank);
  writeFileSync(
    `${OUT}/figD_shrinkage_${bank}.svg`,
    lineChart({
      title: `D: wavelet shrinkage (${bank})`,
      xLabel: "noise sigma",
      yLabel: "MSE / sigma^2",
      logY: true,
      series: [
        {
          name: "universal, hard",
          points: rows.map((r) => [r.sigma, r.universalHard / r.sigma ** 2]),
          color: "#dc2626",
        },
        {
          name: "universal, soft",
          points: rows.map((r) => [r.sigma, r.universalSoft / r.sigma ** 2]),
          color: "#f59e0b",
        },
        {
          name: "SURE, soft",
          points: rows.map((r) => [r.sigma, r.sureSoft / r.sigma ** 2]),
          color: "#2563eb",
        },
        {
          name: "oracle, soft",
          points: rows.map((r) => [r.sigma, r.oracleSoft / r.sigma ** 2]),
          color: "#16a34a",
          dash: "5 4",
        },
      ],
      width: 720,
      height: 450,
    }),
  );
}

// Experiment E: per-level energy.
const eColor = {
  scene: "#2563eb",
  smooth: "#16a34a",
  checker: "#dc2626",
  smoothPeriodic: "#9333ea",
  planeEdge: "#ea580c",
};
const eSeries = (names) =>
  names.flatMap((f) =>
    ["haar", "d4"].map((bank) => ({
      name: `${f} / ${bank}`,
      points: E.rows
        .find((r) => r.field === f && r.bank === bank)
        .energies.map((v, i) => [i, v])
        .filter(([, v]) => v > 0),
      color: eColor[f],
      dash: bank === "d4" ? "6 4" : "",
    })),
  );

writeFileSync(
  `${OUT}/figE_analysis_fields.svg`,
  lineChart({
    title: "E: detail energy per level -- analysis fields",
    xLabel: "level (support doubles per level)",
    yLabel: "detail energy E_lev",
    logY: true,
    series: eSeries(["smoothPeriodic", "planeEdge"]),
    width: 720,
    height: 450,
  }),
);
writeFileSync(
  `${OUT}/figE_radiance_fields.svg`,
  lineChart({
    title: "E: detail energy per level -- radiance fields",
    xLabel: "level (support doubles per level)",
    yLabel: "detail energy E_lev",
    logY: true,
    series: eSeries(["scene", "smooth", "checker"]),
    width: 720,
    height: 470,
  }),
);

// Experiment F: M-term approximation curves.
writeFileSync(
  `${OUT}/figF_lightfield.svg`,
  lineChart({
    title: "F: M-term wavelet approximation -- 2D vs 4D",
    xLabel: "kept coefficients M",
    yLabel: "relative L2 error",
    logX: true,
    logY: true,
    series: [
      {
        name: "2D image (scene)",
        points: F.curves.image2d.map((p) => [p.keep, p.relError]),
        color: "#2563eb",
      },
      {
        name: "4D light field (sheared texture)",
        points: F.curves.lightfield4d.map((p) => [p.keep, p.relError]),
        color: "#dc2626",
      },
      {
        name: "4D diffuse light field",
        points: F.curves.diffuse4d.map((p) => [p.keep, Math.max(p.relError, 1e-16)]),
        color: "#16a34a",
      },
    ],
    width: 760,
    height: 470,
  }),
);

// Experiment G: variance ratio of the block-mean integral.
writeFileSync(
  `${OUT}/figG_integral_skipping.svg`,
  lineChart({
    title: "G: integral from block means -- variance ratio vs level",
    xLabel: "level j (blocks = 4^j)",
    yLabel: "Var(block integral) / Var(plain MC)",
    logY: true,
    series: [
      {
        name: "measured (details skipped)",
        points: G.levels.map((l) => [l, G.varRatio[l]]),
        color: "#2563eb",
      },
      {
        name: "theory 1 - rho^2",
        points: G.levels.map((l) => [l, 1 - G.rho2Exact[l]]),
        color: "#93c5fd",
        dash: "5 4",
      },
    ],
    width: 720,
    height: 440,
  }),
);

// Experiment H: residual rendering error vs recomputed coefficient fraction.
const hVelocities = [...new Set(H.rows.map((r) => r.velocity))];
for (const v of hVelocities) {
  const seriesH = [];
  const hMethods = [
    ["independent", "#2563eb"],
    ["anchored", "#dc2626"],
    ["recursive", "#16a34a"],
  ];
  for (const bank of ["haar", "d4"]) {
    const row = H.rows.find((r) => r.velocity === v && r.bank === bank);
    for (const [m, color] of hMethods) {
      seriesH.push({
        name: `${m} / ${bank}`,
        points: row.fractions.map((p, i) => [p, row[m][i]]),
        color,
        dash: bank === "d4" ? "6 4" : "",
      });
    }
  }
  writeFileSync(
    `${OUT}/figH_residual_v${String(v).replace(".", "")}.svg`,
    lineChart({
      title: `H: wavelet residual rendering -- pan speed ${v}/frame`,
      xLabel: "fraction of coefficients recomputed per frame",
      yLabel: "mean relative L2 error",
      logX: true,
      logY: true,
      series: seriesH,
      width: 760,
      height: 470,
    }),
  );
}

// Experiment I: Poisson solver residual histories.
const methodsI = ["jacobi", "cg", "pcg-haar", "pcg-d4", "mg-bilinear", "mg-haar", "mgpcg"];
writeFileSync(
  `${OUT}/figI_poisson.svg`,
  lineChart({
    title: "I: Poisson solver residual histories (N=128)",
    xLabel: "iteration",
    yLabel: "relative residual",
    logX: true,
    logY: true,
    series: methodsI.map((m) => {
      const h = I.rows.find((r) => r.method === m).history;
      const step = Math.max(1, Math.ceil(h.length / 200));
      const pts = [];
      for (let i = 0; i < h.length; i += step) pts.push([i + 1, h[i]]);
      if ((h.length - 1) % step !== 0) pts.push([h.length, h[h.length - 1]]);
      return { name: m, points: pts };
    }),
    width: 760,
    height: 480,
  }),
);

// Experiment J: truncation error of the weighted integral.
writeFileSync(
  `${OUT}/figJ_weighted_truncation.svg`,
  lineChart({
    title: "J: weighted integral -- truncation error vs finest kept level",
    xLabel: "finest kept wavelet level L (levels < L skipped)",
    yLabel: "relative truncation error",
    logY: true,
    series: J.filters.map((flt) => ({
      name: flt.name,
      points: flt.truncation.map((t) => [t.minLevel, Math.max(t.relError, 1e-16)]),
    })),
    width: 720,
    height: 450,
  }),
);

// Experiment J2: SNR pruning curve.
writeFileSync(
  `${OUT}/figJ2_snr_pruning.svg`,
  lineChart({
    title: "J: SNR level pruning -- error vs cost",
    xLabel: "average kept level groups (cost)",
    yLabel: "RMSE",
    logY: true,
    series: [...new Set(JSNR.rows.map((r) => r.filter))].map((f) => ({
      name: f,
      points: JSNR.rows
        .filter((r) => r.filter === f)
        .map((r) => [r.keptLevels, Math.sqrt(r.mse)])
        .sort((a, b) => a[0] - b[0]),
    })),
    width: 720,
    height: 450,
  }),
);

// Experiment K: visibility wavelet significance profile.
writeFileSync(
  `${OUT}/figK_visibility_levels.svg`,
  lineChart({
    title: "K: nonzero visibility wavelet coefficients per level",
    xLabel: "level (support doubles per level)",
    yLabel: "nonzero detail coefficients",
    logY: true,
    series: [{ name: "Haar", points: K.levelNonzero.map((v, i) => [i, v]), color: "#2563eb" }],
    width: 700,
    height: 420,
  }),
);

// Experiment L: wavelet-adaptive advection.
{
  const seriesL = [];
  for (const bank of ["haar", "d4"]) {
    const rows = L.rows.filter((r) => r.bank === bank);
    seriesL.push({
      name: `adaptive / ${bank}`,
      points: rows.map((r) => [r.fraction, r.adaptiveError]),
      color: bank === "haar" ? "#2563eb" : "#60a5fa",
      dash: bank === "d4" ? "6 4" : "",
    });
    seriesL.push({
      name: `posthoc / ${bank}`,
      points: rows.map((r) => [r.fraction, r.posthocError]),
      color: bank === "haar" ? "#dc2626" : "#f87171",
      dash: bank === "d4" ? "6 4" : "",
    });
  }
  writeFileSync(
    `${OUT}/figL_transport.svg`,
    lineChart({
      title: "L: wavelet-adaptive advection -- error vs carried coefficients",
      xLabel: "fraction of detail coefficients carried",
      yLabel: "relative L2 error vs exact solution",
      logX: true,
      logY: true,
      series: seriesL,
      width: 760,
      height: 470,
    }),
  );
}

// Experiment M: temporal coherence of the coefficient support.
for (const v of [0.005, 0.02]) {
  const seriesM = [];
  for (const bank of ["haar", "d4"]) {
    const rowsM = M.rows.filter((r) => r.velocity === v && r.bank === bank);
    for (const [key, color] of [
      ["independent", "#2563eb"],
      ["mask", "#dc2626"],
      ["residual", "#16a34a"],
    ]) {
      seriesM.push({
        name: `${key} / ${bank}`,
        points: rowsM.map((r) => [r.fraction, r[key]]),
        color,
        dash: bank === "d4" ? "6 4" : "",
      });
    }
  }
  writeFileSync(
    `${OUT}/figM_temporal_v${String(v).replace(".", "")}.svg`,
    lineChart({
      title: `M: coefficient reuse -- pan speed ${v}/frame`,
      xLabel: "fraction of coefficients kept",
      yLabel: "mean relative L2 error",
      logX: true,
      logY: true,
      series: seriesM,
      width: 760,
      height: 470,
    }),
  );
}

// Experiment N: M-term vs subband low-rank.
for (const field of ["scene", "smooth"]) {
  const seriesN = [];
  for (const bank of ["haar", "d4"]) {
    const rowsN = Nres.rows.filter((r) => r.field === field && r.bank === bank);
    for (const [key, color] of [
      ["mTerm", "#2563eb"],
      ["lowRank", "#dc2626"],
      ["blockLowRank", "#f59e0b"],
      ["hybrid", "#16a34a"],
    ]) {
      seriesN.push({
        name: `${key === "mTerm" ? "M-term" : "low-rank"} / ${bank}`,
        points: rowsN.map((r) => [r.budget, r[key]]),
        color,
        dash: bank === "d4" ? "6 4" : "",
      });
    }
  }
  writeFileSync(
    `${OUT}/figN_lowrank_${field}.svg`,
    lineChart({
      title: `N: M-term vs subband low-rank -- ${field}`,
      xLabel: "coefficient budget K",
      yLabel: "relative L2 error",
      logX: true,
      logY: true,
      series: seriesN,
      width: 760,
      height: 470,
    }),
  );
}

// Experiment O: coefficient-wise importance sampling vs adaptive sampling.
for (const field of ["scene", "smooth"]) {
  const rowsO = O.rows.filter((r) => r.field === field);
  writeFileSync(
    `${OUT}/figO_coefficient_is_${field}.svg`,
    lineChart({
      title: `O: coefficient-wise importance sampling -- ${field}`,
      xLabel: "sample budget N",
      yLabel: "RMSE",
      logX: true,
      logY: true,
      series: [
        ["is-all", "isAll", "#dc2626"],
        ["is-threshold", "isThreshold", "#f59e0b"],
        ["is-oracle", "isOracle", "#9333ea"],
        ["adaptive quadtree", "adaptive", "#2563eb"],
      ].map(([name, key, color]) => ({
        name,
        points: rowsO.map((r) => [r.budget, r[key]]),
        color,
      })),
      width: 760,
      height: 470,
    }),
  );
}

// Experiment X: LED SPD compression -- worst-patch DeltaE00 vs storage.
writeFileSync(
  `${OUT}/figX_led_spd.svg`,
  lineChart({
    title: "X: LED SPD compression -- max DeltaE00 on unseen patches vs stored values K",
    xLabel: "stored values K",
    yLabel: "max DeltaE00 (test patches)",
    logX: true,
    logY: true,
    series: ["magnitude", "contribW", "contribP", "uniform"].map((m, i) => ({
      name: m,
      points: X.rows.filter((r) => r.method === m && r.spd === "cool").map((r) => [r.K, Math.max(r.dEmax, 1e-9)]),
      color: ["#2563eb", "#dc2626", "#9333ea", "#16a34a"][i],
    })),
    width: 760,
    height: 470,
  }),
);

// Experiment H: keyframe re-initialization for the recursive chain.
for (const v of [0.005, 0.02]) {
  const row = H.rows.find((r) => r.velocity === v && r.bank === "haar");
  writeFileSync(
    `${OUT}/figH_keyframes_v${String(v).replace(".", "")}.svg`,
    lineChart({
      title: `H: keyframe re-initialization -- pan speed ${v}/frame (Haar)`,
      xLabel: "fraction of coefficients recomputed per frame",
      yLabel: "mean relative L2 error",
      logX: true,
      logY: true,
      series: [1, 2, 4, 8].map((k, i) => ({
        name: k === 1 ? "k=1 (independent)" : k === 8 ? "k=8 (pure reuse)" : `k=${k}`,
        points: row.fractions.map((p, j) => [p, row.keyframed[j].intervals.find((x) => x.interval === k).error]),
        color: ["#dc2626", "#f59e0b", "#16a34a", "#2563eb"][i],
      })),
      width: 760,
      height: 470,
    }),
  );
}

{
  const kaseName = "high contrast 1000:1";
  const methodsVC = ["cg", "pcg-haar", "mg-bilinear", "mg-haar", "mg-line-haar", "mgpcg"];
  writeFileSync(
    `${OUT}/figI_variable_coefficient.svg`,
    lineChart({
      title: "I: variable-coefficient Poisson -- residual histories (1000:1 contrast)",
      xLabel: "iteration",
      yLabel: "relative residual",
      logX: true,
      logY: true,
      series: methodsVC.map((m) => {
        const h = IVC.rows.find((r) => r.case === kaseName && r.method === m).history;
        const step = Math.max(1, Math.ceil(h.length / 200));
        const pts = [];
        for (let i = 0; i < h.length; i += step) pts.push([i + 1, h[i]]);
        if ((h.length - 1) % step !== 0) pts.push([h.length, h[h.length - 1]]);
        return { name: m, points: pts };
      }),
      width: 760,
      height: 480,
    }),
  );
}

// Experiment P: kernel time CPU vs GPU.
{
  const pRowF = (N, bank, mode) => P.rows.find((r) => r.N === N && r.bank === bank && r.mode === mode);
  const gpuF = (N, key) => gpuRows.find((r) => r.N === N)?.[key];
  const specs = [
    ["CPU 1level / haar", "#2563eb", "", (N) => pRowF(N, "haar", "1level").ms],
    ["CPU 1level / d4", "#60a5fa", "6 4", (N) => pRowF(N, "d4", "1level").ms],
    ["CPU multilevel / haar", "#16a34a", "", (N) => pRowF(N, "haar", "multilevel").ms],
    ["GPU naive / haar", "#f59e0b", "", (N) => gpuF(N, "naive")],
    ["GPU fused / haar", "#dc2626", "", (N) => gpuF(N, "fused")],
    ["GPU vec4io / haar", "#be123c", "", (N) => gpuF(N, "vec4io")],
    ["GPU shared / haar", "#7c3aed", "6 4", (N) => gpuF(N, "shared")],
    ["GPU fused multilevel", "#9333ea", "6 4", (N) => gpuF(N, "multi")],
    ["GPU multilevel ping-pong", "#0d9488", "", (N) => gpuF(N, "multipp")],
    ["GPU multilevel ping-pong vec4", "#0d9488", "4 3", (N) => gpuF(N, "multippv")],
  ];
  const seriesP = specs
    .map(([name, color, dash, fn]) => ({
      name,
      color,
      dash,
      points: P.sizes.map((N) => [N, fn(N)]).filter(([, v]) => v !== undefined),
    }))
    .filter((s) => s.points.length > 0);
  writeFileSync(
    `${OUT}/figP_kernel.svg`,
    lineChart({
      title: "P: 2D Haar transform -- CPU vs GPU",
      xLabel: "N",
      yLabel: "ms per transform",
      logX: true,
      logY: true,
      series: seriesP,
      width: 760,
      height: 480,
    }),
  );
}
// Experiment Q: weighted versus plain pruning.
writeFileSync(
  `${OUT}/figQ_weighted_pruning.svg`,
  lineChart({
    title: "Q: temporal weighted integral -- pruning error vs kept coefficients",
    xLabel: "kept coefficients M",
    yLabel: "relative error of the integral",
    logX: true,
    logY: true,
    series: [
      { name: "prune by |c|", points: Q.rows.map((r) => [r.M, Math.max(r.plain, 1e-16)]), color: "#dc2626" },
      { name: "prune by |c d|", points: Q.rows.map((r) => [r.M, Math.max(r.weighted, 1e-16)]), color: "#2563eb" },
    ],
    width: 760,
    height: 470,
  }),
);
// Experiment F2: shear-aligned light field.
writeFileSync(
  `${OUT}/figF2_shear.svg`,
  lineChart({
    title: "F: shear-aligned light field -- error at M=4096 vs shear",
    xLabel: "shear b (true disparity 0.5)",
    yLabel: "relative L2 error at M=4096",
    logY: true,
    series: [
      {
        name: "Haar M-term",
        points: FS.rows.map((r) => [r.shear, Math.max(r.curve.find((p) => p.keep === 4096).relError, 1e-16)]),
        color: "#2563eb",
      },
    ],
    width: 700,
    height: 430,
  }),
);
// Experiment R: 3D Poisson residual histories.
{
  const methodsR = ["cg", "pcg-haar", "mg-bilinear", "mg-haar", "mgpcg"];
  writeFileSync(
    `${OUT}/figR_poisson3d.svg`,
    lineChart({
      title: "R: 3D Poisson solver residual histories (N=32)",
      xLabel: "iteration",
      yLabel: "relative residual",
      logX: true,
      logY: true,
      series: methodsR.map((m) => {
        const h = R.rows.find((r) => r.method === m).history;
        const step = Math.max(1, Math.ceil(h.length / 200));
        const pts = [];
        for (let i = 0; i < h.length; i += step) pts.push([i + 1, h[i]]);
        if ((h.length - 1) % step !== 0) pts.push([h.length, h[h.length - 1]]);
        return { name: m, points: pts };
      }),
      width: 760,
      height: 480,
    }),
  );
}
// Experiment S: spatio-temporal transform vs per-frame coding.
{
  const seriesS = [];
  for (const v of [0.005, 0.02]) {
    const rowsS = Sres.rows.filter((r) => r.velocity === v);
    const color = v === 0.005 ? "#2563eb" : "#dc2626";
    seriesS.push({ name: `per-frame / v=${v}`, points: rowsS.map((r) => [r.budget, r.perFrame]), color });
    seriesS.push({ name: `3D / v=${v}`, points: rowsS.map((r) => [r.budget, r.spatioTemporal]), color, dash: "6 4" });
  }
  writeFileSync(
    `${OUT}/figS_spatiotemporal.svg`,
    lineChart({
      title: "S: 3D spatio-temporal vs per-frame wavelet coding",
      xLabel: "total coefficient budget K",
      yLabel: "mean relative L2 error",
      logX: true,
      logY: true,
      series: seriesS,
      width: 760,
      height: 470,
    }),
  );
}
// Experiment K2: soft-shadow visibility.
writeFileSync(
  `${OUT}/figK2_soft_visibility.svg`,
  lineChart({
    title: "K: soft-shadow visibility -- skipped fraction and error vs tolerance",
    xLabel: "tolerance tau",
    yLabel: "fraction",
    logY: true,
    series: [
      { name: "skipped area", points: KS.rows.map((r) => [r.tau, Math.max(r.skippedFraction, 1e-16)]), color: "#2563eb" },
      { name: "relative image error", points: KS.rows.map((r) => [r.tau, Math.max(r.relError, 1e-16)]), color: "#dc2626" },
    ],
    width: 720,
    height: 440,
  }),
);
// ------------------------------------------------------------- reconstructions
const gt = groundTruthImage("scene");
writePGM(`${OUT}/scene_ground_truth.pgm`, gt.img, gt.N);
const ad = adaptiveSampleImage("scene", 4096, 123);
writePGM(`${OUT}/scene_adaptive_N4096.pgm`, ad.img, ad.N);
writePGM(`${OUT}/visibility_mask.pgm`, K.mask, K.grid);
console.log(`adaptive leaves at N=4096: ${ad.leaves}`);

// ------------------------------------------------------------- markdown report
const f2 = (v) => Number(v).toFixed(2);
const f3 = (v) => Number(v).toFixed(3);
const f4 = (v) => Number(v).toFixed(4);
const sci = (v) => Number(v).toExponential(2);
const table = (header, rows) =>
  [`| ${header.join(" | ")} |`, `| ${header.map(() => "---").join(" | ")} |`, ...rows.map((r) => `| ${r.join(" | ")} |`)].join("\n");

const FIELDS = ["scene", "smooth", "checker"];
const BANKS = ["haar", "d4"];
const getA = (field, bank, keep) => A.rows.find((r) => r.field === field && r.bank === bank && r.keep === keep).relError;

const slopeTable = table(
  ["フィールド", "Haar 指数", "Daubechies-2 指数"],
  FIELDS.map((f) => [f, f2(A.slopes[`${f}/haar`]), f2(A.slopes[`${f}/d4`])]),
);

const selM = [256, 1024, 4096, 16384];
const approxTable = table(
  ["フィールド", "基底", ...selM.map((m) => `M=${m}`)],
  FIELDS.flatMap((f) => BANKS.map((b) => [f, b, ...selM.map((m) => getA(f, b, m).toExponential(2))])),
);

const bSections = B.map((b) => {
  const rows = b.budgets.map((n, i) => [
    n,
    `${f4(b.adaptive[i].mean)} ± ${f4(b.adaptive[i].std)}`,
    f4(b.uniformPixel[i]),
    `${f4(b.uniformBest[i])} (j=${b.uniformBestLevel[i]})`,
    f3(b.uniformBest[i] / b.adaptive[i].mean),
  ]);
  return `### ${b.label}\n\n${table(["N", "wavelet-adaptive RMSE", "uniform (pixel) RMSE", "best uniform RMSE", "best/adaptive"], rows)}`;
}).join("\n\n");

const cTable = table(
  ["j", "rho^2", "exact control (measured)", "theory (1-rho^2)(N0+N)/N", "estimated control (measured)"],
  C.levels.map((l) => [
    l,
    f4(C.rho2Exact[l]),
    f4(C.varRatioExact[l]),
    f4((1 - C.rho2Exact[l]) * ((C.N0 + C.N) / C.N)),
    f4(C.varRatioEstimated[l]),
  ]),
);

const dTable = (bank) =>
  table(
    ["sigma", "universal hard", "universal soft", "SURE soft", "oracle soft", "oracle hard", "tau_SURE/sigma"],
    D.rows
      .filter((r) => r.bank === bank)
      .map((r) => [
        r.sigma,
        f3(r.universalHard / r.sigma ** 2),
        f3(r.universalSoft / r.sigma ** 2),
        f3(r.sureSoft / r.sigma ** 2),
        f3(r.oracleSoft / r.sigma ** 2),
        f3(r.oracleHard / r.sigma ** 2),
        f2(r.tauSureOverSigma),
      ]),
  );

const dRow = (bank, sigma) => D.rows.find((r) => r.bank === bank && r.sigma === sigma);
const dRatio = (bank, sigma, key) => dRow(bank, sigma)[key] / dRow(bank, sigma).oracleSoft;

const eTable = table(
  ["場", "Haar e", "D4 e"],
  E.rows
    .filter((r) => r.bank === "haar")
    .map((rH) => {
      const rD = E.rows.find((r) => r.field === rH.field && r.bank === "d4");
      return [rH.field, f2(rH.exponent), f2(rD.exponent)];
    }),
);

const eRow = (field, bank) => E.rows.find((r) => r.field === field && r.bank === bank);

const firstExact = (curve) => {
  const p = curve.find((q) => q.relError < 1e-12);
  return p ? p.keep : null;
};
const diffuseExact = firstExact(F.curves.diffuse4d);
const fsTable = table(
  ["せん断 b", "指数", "M=1024", "M=4096", "M=16384"],
  FS.rows.map((r) => [r.shear, f3(r.slope), ...[1024, 4096, 16384].map((M) => sci(r.curve.find((p) => p.keep === M).relError))]),
);
const fsRow = (b) => FS.rows.find((r) => r.shear === b);
const arRow = (b) => FAR.rows.find((r) => r.shear === b);
const fmlTable = table(
  ["構成", "層数", "指数"],
  FML.rows.map((r) => [r.name, r.layers, f3(r.slope)]),
);
const flwTable = table(
  ["予算 M", "単純 M 項", "層別整列 (最良)", "最良分割", "gain"],
  FLW.rows.map((r) => [r.budget, sci(r.plain), sci(r.layered), r.split, f2(r.gain)]),
);
const foTable = table(
  ["前景視差", "背景視差", "前景のみ", "背景のみ", "遮蔽あり"],
  FO.rows.map((r) => [r.front, r.back, f3(r.frontSlope), f3(r.backSlope), f3(r.occludedSlope)]),
);

const fTable = table(
  ["信号", "測定指数", "理論 (エッジ支配)", "備考"],
  [
    ["2D image (scene)", f2(F.slopes.image2d), "-1/2", "滑らかな領域でより速い"],
    ["4D light field (sheared texture)", f3(F.slopes.lightfield4d), "-1/6 = -0.167", "せん断が軸と整合しない"],
    ["4D diffuse light field", "-", "有効次元 2", diffuseExact ? `M=${diffuseExact} で厳密` : "厳密化せず"],
  ],
);

const gIdentity = (bank) => G.identity.find((r) => r.bank === bank).maxDeviation;
const gTable = table(
  ["j", "rho^2", "理論 (1−rho^2)", "実測分散比"],
  G.levels.map((l) => [l, f4(G.rho2Exact[l]), f4(1 - G.rho2Exact[l]), f4(G.varRatio[l])]),
);

const hSel = [0.01, 0.05, 0.2];
const hRow = (v, bank, p, key) => {
  const row = H.rows.find((r) => r.velocity === v && r.bank === bank);
  return row[key][row.fractions.indexOf(p)];
};
const hTable = table(
  ["pan/frame", "基底", "fraction", "independent", "anchored", "recursive", "indep/anchored"],
  H.rows.flatMap((row) =>
    hSel.map((p) => {
      const i = row.fractions.indexOf(p);
      return [
        row.velocity,
        row.bank,
        p,
        sci(row.independent[i]),
        sci(row.anchored[i]),
        sci(row.recursive[i]),
        f2(row.independent[i] / row.anchored[i]),
      ];
    }),
  ),
);

const kfError = (velocity, bank, p, interval) => {
  const row = H.rows.find((r) => r.velocity === velocity && r.bank === bank);
  const i = row.fractions.indexOf(p);
  return row.keyframed[i].intervals.find((k) => k.interval === interval).error;
};
const hAdaptTable = table(
  ["pan/frame", "基底", "fraction", "best fixed k", "adaptive θ=0.05", "adaptive θ=0.2"],
  [0.005, 0.02].flatMap((v) =>
    [0.02, 0.05, 0.1].flatMap((p) =>
      ["haar", "d4"].map((bank) => {
        const row = H.rows.find((r) => r.velocity === v && r.bank === bank);
        const i = row.fractions.indexOf(p);
        const best = row.keyframed[i].intervals.reduce((a, b) => (b.error < a.error ? b : a));
        const rule = (theta) => row.adaptiveKeyframed[i].rules.find((x) => x.theta === theta).error;
        return [v, bank, p, `k=${best.interval} (${sci(best.error)})`, sci(rule(0.05)), sci(rule(0.2))];
      }),
    ),
  ),
);
const hKfTable = table(
  ["pan/frame", "基底", "fraction", "k=1 (独立)", "k=2", "k=4", "k=8 (再利用)"],
  [0.005, 0.02].flatMap((v) =>
    [0.02, 0.05, 0.1].flatMap((p) =>
      ["haar", "d4"].map((bank) => [v, bank, p, ...[1, 2, 4, 8].map((k) => sci(kfError(v, bank, p, k)))]),
    ),
  ),
);

const iRow = (m) => I.rows.find((r) => r.method === m);
const iWmgRow = (full) => IWMG.find((r) => r.full === full) ?? null;
const iWmgTable = table(
  ["平滑化", "反復", "収束", "最終残差"],
  [[false, IWMG[0]], [true, IWMG[1]]].map(([full, r]) => [full ? "全空間" : "詳細空間のみ", r.iterations, r.converged ? "yes" : "no", sci(r.finalResidual)]),
);
const iwpcgTable = table(
  ["N", "CG", "WMG-PCG"],
  IWPCG.map((r) => [
    r.N,
    `${r.rows[0].iterations}${r.rows[0].converged ? "" : " (未収束)"}`,
    `${r.rows[1].iterations}${r.rows[1].converged ? "" : " (未収束)"}`,
  ]),
);
const iTable = table(
  ["手法", "反復数", "最終残差", "最終誤差"],
  I.rows.map((r) => [r.method, r.iterations, sci(r.finalResidual), sci(r.finalError)]),
);
const ivcTable = table(
  ["係数場", "手法", "反復数", "収束", "最終残差", "最終誤差"],
  IVC.rows.map((r) => [r.case, r.method, r.iterations, r.converged ? "yes" : "no", sci(r.finalResidual), sci(r.finalError)]),
);
const ivcRow = (kase, method) => IVC.rows.find((r) => r.case === kase && r.method === method);
const icRow = (C, transfer) => IC.rows.find((r) => r.contrast === C && r.transfer === transfer);
const icTable = table(
  ["コントラスト", "双一次 MG", "Haar MG"],
  IC.contrasts.map((C) => [C, icRow(C, "bilinear").iterations, icRow(C, "haar").iterations]),
);
const ioRow = (transfer, omega) => IO.rows.find((r) => r.transfer === transfer && Math.abs(r.omega - omega) < 1e-9);
const ioTable = table(
  ["ω", "双一次 MG 反復", "Haar MG 反復"],
  [...new Set(IO.rows.map((r) => r.omega))].map((omega) => [
    omega.toFixed(3),
    `${ioRow("bilinear", omega).iterations}${ioRow("bilinear", omega).converged ? "" : " (未収束)"}`,
    `${ioRow("haar", omega).iterations}${ioRow("haar", omega).converged ? "" : " (未収束)"}`,
  ]),
);
const rSemiRow = (kase) => RSemi.rows.find((r) => r.case === kase);
const rGalRow = (kase, smoother = "point") => RSemiG.rows.find((r) => r.case === kase && r.smoother === smoother);
const rSemiTable = table(
  ["係数場", "再離散化 + 4 倍スケーリング", "Galerkin (点)", "Galerkin (x 線)", "Galerkin (y/z 線)"],
  [...new Set(RSemi.rows.map((r) => r.case))].map((kase) => [
    kase,
    `${rSemiRow(kase).iterations} (${rSemiRow(kase).converged ? "収束" : "未収束"})`,
    `${rGalRow(kase).iterations} (${rGalRow(kase).converged ? "収束" : "未収束"})`,
    `${rGalRow(kase, "line-x").iterations} (${rGalRow(kase, "line-x").converged ? "収束" : "未収束"})`,
    `${rGalRow(kase, "line-yz").iterations} (${rGalRow(kase, "line-yz").converged ? "収束" : "未収束"})`,
  ]),
);
const rExactRow = (kase, smoother) => RSemiE.rows.find((r) => r.case === kase && r.smoother === smoother);
const rYRow = (kase) => RSemiY.rows.find((r) => r.case === kase);
const rvcRow = (kase, smoother) => RVC.rows.find((r) => r.case === kase && r.smoother === smoother);
const rvcTable = table(
  ["係数場 (N=32)", "点スムーザ", "x 線スムーザ"],
  [...new Set(RVC.rows.map((r) => r.case))].map((kase) => [
    kase,
    `${rvcRow(kase, "point").iterations} (${rvcRow(kase, "point").converged ? "収束" : "未収束"})`,
    `${rvcRow(kase, "line-x").iterations} (${rvcRow(kase, "line-x").converged ? "収束" : "未収束"})`,
  ]),
);
const rExactTable = table(
  ["係数場 (N=16)", "点スムーザ", "y/z 線スムーザ", "x 線 (Galerkin 厳密行)"],
  [...new Set(RSemiE.rows.map((r) => r.case))].map((kase) => [
    kase,
    `${rExactRow(kase, "point").iterations} (${rExactRow(kase, "point").converged ? "収束" : "未収束"})`,
    `${rExactRow(kase, "line-yz").iterations} (${rExactRow(kase, "line-yz").converged ? "収束" : "未収束"})`,
    `${rExactRow(kase, "line-x-row").iterations} (${rExactRow(kase, "line-x-row").converged ? "収束" : "未収束"})`,
  ]),
);
const fmtRes = (r) => `${r.iterations} (${r.converged ? "収束" : "未収束"})`;
const rvcxTable = table(
  ["x のみ粗化", "強 x", "強 y,z"],
  [
    ["MG (V サイクル)", fmtRes(RVCX[0].mg), fmtRes(RVCX[1].mg)],
    ["CG", fmtRes(RVCX[0].cg), fmtRes(RVCX[1].cg)],
    ["PCG (WMG 前処理)", fmtRes(RVCX[0].pcg), fmtRes(RVCX[1].pcg)],
  ],
);
const rTable = table(
  ["手法", "反復数", "収束", "最終残差", "最終誤差"],
  R.rows.map((r) => [r.method, r.iterations, r.converged ? "yes" : "no", sci(r.finalResidual), sci(r.finalError)]),
);
const rRow = (m) => R.rows.find((r) => r.method === m);
const sRow = (v, K, shear = 0) => Sres.rows.find((r) => r.velocity === v && r.budget === K && r.shear === shear);
const sTable = table(
  ["pan/frame", "予算 K", "per-frame 2D", "3D 時空間", "gain"],
  Sres.rows.filter((r) => r.shear === 0).map((r) => [r.velocity, r.budget, sci(r.perFrame), sci(r.spatioTemporal), f2(r.gain)]),
);
const strRow = (v, shear = 0) => STR.find((r) => r.shear === shear).rows.find((r) => r.velocity === v);
const strTable = table(
  ["pan/frame", "せん断", "実効時間ランク (エネルギー重み付き)", "最大特異値の割合", "最大ランク"],
  STR.flatMap((res) => res.rows.map((r) => [r.velocity, res.shear, f2(r.meanRank), f3(r.meanTop1), `${r.maxRank}/${res.T}`])),
);
const slrTable = table(
  ["pan/frame", "せん断", "総予算 B", "フレーム独立 2D", "時間低ランク", "gain"],
  SLR.flatMap((res) => res.rows.map((r) => [r.velocity, res.shear, r.budget, sci(r.perFrame), sci(r.temporalLowRank), f2(r.gain)])),
);
const sShearTable = table(
  ["pan/frame", "せん断", "K=256 gain", "K=1024 gain", "K=4096 gain"],
  [0.005, 0.02].flatMap((v) =>
    [0, 0.5, 1].map((s) => [v, s, ...[256, 1024, 4096].map((K) => f2(sRow(v, K, s).gain))]),
  ),
);
const rlRow = (kase, smoother) => RLine.rows.find((r) => r.case === kase && r.smoother === smoother);
const rLineTable = table(
  ["係数場", "点スムーザ", "x 線のみ", "方向適応", "x/y/z 交互"],
  [...new Set(RLine.rows.map((r) => r.case))].map((kase) => [
    kase,
    ...[ "point", "line-x", "line-adaptive", "line-alternate" ].map((s) => `${rlRow(kase, s).iterations} (${rlRow(kase, s).converged ? "収束" : "未収束"})`),
  ]),
);

const jEst = J.estimatorComparison;
const jFilterTable = table(
  ["フィルタ", "レベル別 |寄与| (細→粗)", "近似ブロック", "Σ/N²", "dense 厳密値"],
  J.filters.map((flt) => [
    flt.name,
    flt.levelAbsContribution.map((v) => v.toExponential(1)).join(", "),
    Math.abs(flt.approx).toExponential(1),
    f4((flt.approx + flt.levelContribution.reduce((a, b) => a + b, 0)) / (J.N * J.N)),
    f4(flt.exactValue),
  ]),
);
const jTable = table(
  ["推定法", "平均", "分散", "plain 比 (分散)"],
  [
    ["plain global MC", f4(jEst.plain.mean), sci(jEst.plain.variance), "1"],
    ["pixel block mean (details skipped)", f4(jEst.blockMean.mean), sci(jEst.blockMean.variance), String(Math.round(jEst.plain.variance / jEst.blockMean.variance))],
    ["importance sampling from w", f4(jEst.importance.mean), sci(jEst.importance.variance), String(Math.round(jEst.plain.variance / jEst.importance.variance))],
  ],
);
const jSnrRow = (filter, z) => JSNR.rows.find((r) => r.filter === filter && r.z === z);
const jTruth = (filter) => JSNR.levelTruth.find((t) => t.filter === filter);
const jSnrTable = table(
  ["フィルタ", "z", "保持レベル", "バイアス", "分散", "RMSE"],
  JSNR.rows.map((r) => [r.filter, r.z, f2(r.keptLevels), sci(r.bias), sci(r.variance), sci(Math.sqrt(r.mse))]),
);
const BOX = "box (dyadic pixel)";
const GAUSS = "Gaussian (sigma=1/32)";

const kRow = (name) => K.rows.find((r) => r.method === name);
const ksTable = table(
  ["tau", "省略率", "シェーディング評価", "ブロックテスト", "相対誤差"],
  KS.rows.map((r) => [r.tau, `${(100 * r.skippedFraction).toFixed(1)}%`, r.shadedEvaluations, r.blockTests, r.relError === 0 ? "0" : sci(r.relError)]),
);
const ksRow = (tau) => KS.rows.find((r) => r.tau === tau);
const ks3Row = (tau) => KS3.rows.find((r) => r.tau === tau);
const ks3Table = table(
  ["tau", "省略率", "ブロックテスト", "相対誤差"],
  KS3.rows.map((r) => [r.tau, `${(100 * r.skippedFraction).toFixed(1)}%`, r.blockTests, r.relError === 0 ? "0" : sci(r.relError)]),
);
const kpRow = (bound, tau) => KP.rows.find((r) => r.bound === bound && r.tau === tau);
const kpTable = table(
  ["tau", "最大値上界 省略率", "包除上界 省略率", "誤差 (共通)"],
  [...new Set(KP.rows.map((r) => r.tau))].map((tau) => [
    tau,
    `${(100 * kpRow("max", tau).skippedFraction).toFixed(1)}%`,
    `${(100 * kpRow("inclusion", tau).skippedFraction).toFixed(1)}%`,
    kpRow("max", tau).relError === 0 ? "0" : sci(kpRow("max", tau).relError),
  ]),
);
const ktTable = table(
  ["フレーム", "全体走査テスト", "増分更新テスト", "変更リーフ", "省略率"],
  KT.rows.map((r) => [r.frame, r.fullTests, r.incrementalTests, r.changedLeaves, `${(100 * r.skippedFraction).toFixed(1)}%`]),
);
const ktbTable = table(
  ["フレーム", "全体走査テスト", "境界画素", "最小ノード集合", "overhead"],
  KTB.rows.map((r) => [r.frame, r.fullTests, r.boundaryPixels, r.minimalNodes, f2(r.overhead)]),
);
const ktmTable = table(
  ["フレーム", "全体走査 (幾何)", "予測: 訪問", "予測: 幾何"],
  KTM.rows.map((r) => [r.frame, r.fullTests, r.visits, r.geometry]),
);
const ktm2Row = (k) => KTM2.find((r) => r.interval === k);
const ktm2Table = table(
  ["再構築間隔", "平均 訪問", "平均 幾何"],
  KTM2.map((r) => [r.interval === Infinity ? "なし" : r.interval, f2(r.meanVisits), f2(r.meanGeometry)]),
);
const kTable = table(
  ["手法", "V テスト", "シェーディング評価", "省略率", "相対誤差"],
  K.rows.map((r) => [
    r.method,
    r.visibilityTests,
    r.shadingEvaluations,
    `${(100 * r.skippedFraction).toFixed(1)}%`,
    r.relError === 0 ? "0" : sci(r.relError),
  ]),
);

const lRow = (bank, p) => L.rows.find((r) => r.bank === bank && r.fraction === p);
const rdRow = (seq, B) => RD.rows.find((r) => r.sequence === seq && r.totalRate === B);
const ardTable = table(
  ["ε", "adaptive 平均レート", "adaptive 誤差", "固定 M 誤差", "gain"],
  ARD.map((r) => [r.eps, f2(r.adaptive.meanRate), sci(r.adaptive.error), sci(r.fixed.error), f2(r.gain)]),
);
const ardFBTable = table(
  ["ε", "feedback 平均レート", "feedback 誤差", "固定 M 誤差", "gain"],
  ARDFB.map((r) => [r.eps, f2(r.adaptive.meanRate), sci(r.adaptive.error), sci(r.fixed.error), f2(r.gain)]),
);
const lsTable = table(
  ["スキーム", "fraction", "誤差", "劣化比"],
  LS.rows.map((r) => [r.scheme, r.fraction, sci(r.error), r.ratio !== undefined ? f2(r.ratio) : "1.00"]),
);
const locTable = table(
  ["fraction", "ブロブ場 誤差", "scene 誤差 (Haar)"],
  LOC.rows.map((r) => [r.fraction, sci(r.error), sci(L.rows.find((q) => q.bank === "haar" && q.fraction === r.fraction).adaptiveError)]),
);
const rdTable = table(
  ["系列", "総レート B", "均等配分", "RD 配分", "gain"],
  RD.rows.map((r) => [r.sequence, r.totalRate, sci(r.uniform), sci(r.rateDistortion), f3(r.gain)]),
);
const lTable = table(
  ["基底", "fraction", "保持係数", "adaptive 誤差", "posthoc 誤差", "adaptive/posthoc"],
  L.rows
    .filter((r) => [0.01, 0.05, 0.1, 0.25, 1].includes(r.fraction))
    .map((r) => [r.bank, r.fraction, r.keptCoefficients, sci(r.adaptiveError), sci(r.posthocError), f2(r.adaptiveError / r.posthocError)]),
);

const mRow = (velocity, bank, p) => M.rows.find((r) => r.velocity === velocity && r.bank === bank && r.fraction === p);
const mRefresh = (velocity, bank, p, k) =>
  M.rows.find((r) => r.velocity === velocity && r.bank === bank && r.fraction === p).refreshed.find((x) => x.interval === k);
const mRefreshTable = table(
  ["pan/frame", "基底", "fraction", "mask (no refresh)", "refresh k=2 (再計算)", "refresh k=4 (再計算)", "independent", "residual"],
  [0.005, 0.02].flatMap((v) =>
    [0.05, 0.25].flatMap((p) =>
      ["haar", "d4"].map((bank) => {
        const row = M.rows.find((r) => r.velocity === v && r.bank === bank && r.fraction === p);
        const r2 = mRefresh(v, bank, p, 2);
        const r4 = mRefresh(v, bank, p, 4);
        return [v, bank, p, sci(row.mask), `${sci(r2.error)} (${r2.meanRecomputed.toFixed(0)})`, `${sci(r4.error)} (${r4.meanRecomputed.toFixed(0)})`, sci(row.independent), sci(row.residual)];
      }),
    ),
  ),
);const mTable = table(
  ["pan/frame", "基底", "fraction", "Jaccard", "新規率", "independent", "mask", "residual"],
  M.rows.map((r) => [r.velocity, r.bank, r.fraction, f3(r.jaccard), f3(r.newFraction), sci(r.independent), sci(r.mask), sci(r.residual)]),
);

const nRow = (field, bank, K) => Nres.rows.find((r) => r.field === field && r.bank === bank && r.budget === K);
const nTable = table(
  ["場", "基底", "予算 K", "M-term", "低ランク", "ブロック低ランク", "ハイブリッド", "残差ハイブリッド", "hybrid/min(純粋)"],
  [256, 1024, 2048].flatMap((K) =>
    ["scene", "smooth"].flatMap((field) =>
      ["haar", "d4"].map((bank) => {
        const r = nRow(field, bank, K);
        return [field, bank, K, sci(r.mTerm), sci(r.lowRank), sci(r.blockLowRank), sci(r.hybrid), sci(r.residualHybrid), f2(r.hybrid / Math.min(r.mTerm, r.lowRank, r.blockLowRank))];
      }),
    ),
  ),
);

const oTable = table(
  ["場", "N", "is-all", "is-threshold", "is-oracle", "adaptive", "adaptive/is-threshold"],
  O.rows.map((r) => [r.field, r.budget, sci(r.isAll), sci(r.isThreshold), sci(r.isOracle), sci(r.adaptive), f2(r.adaptive / r.isThreshold)]),
);
const oRow = (field, budget) => O.rows.find((r) => r.field === field && r.budget === budget);
const xRow = (spd, method, K) => X.rows.find((r) => r.spd === spd && r.method === method && r.K === K);
const xTable = table(
  ["SPD", "K", "magnitude dEmax", "contribW dEmax", "contribP dEmax", "uniform dEmax"],
  ["cool", "neutral", "warm", "violet", "laser"].flatMap((s) => [8, 16, 32].map((K) => [s, K, f2(xRow(s, "magnitude", K).dEmax), f2(xRow(s, "contribW", K).dEmax), f2(xRow(s, "contribP", K).dEmax), f2(xRow(s, "uniform", K).dEmax)])),
);
const pRow = (N, bank, mode) => P.rows.find((r) => r.N === N && r.bank === bank && r.mode === mode);
const wTable = table(
  ["場", "tau", "保持係数", "最良基底 誤差^2", "標準基底 誤差^2", "gain"],
  W.rows.map((r) => [r.field, r.tau.toExponential(0), r.kept, sci(r.bestBasisError2), sci(r.standardError2), f2(r.gain)]),
);
const w4Table = table(
  ["tau", "保持係数", "最良基底 誤差^2", "標準基底 誤差^2", "gain"],
  W4.rows.map((r) => [r.tau.toExponential(0), r.kept, sci(r.bestBasisError2), sci(r.standardError2), f2(r.gain)]),
);
const uTable = table(
  ["z 積分", "tau", "省略率", "ブロック評価", "sigma 評価", "相対誤差"],
  [U, UA].flatMap((res) =>
    res.rows.map((r) => [
      res.mode === "adaptive" ? "適応 (maxDepth 8)" : "固定スライス",
      r.tau,
      `${(100 * r.skippedFraction).toFixed(1)}%`,
      r.blockEvals,
      r.sigmaEvals,
      r.relError === 0 ? "0" : sci(r.relError),
    ]),
  ),
);
const tRow = (mode, smoother) => Tres.rows.find((r) => r.mode === mode && r.smoother === smoother);
const teRow = (mode, smoother) => TE8.find((r) => r.mode === mode && r.smoother === smoother);
const tExactTable = table(
  ["N", "構成", "スムーザ", "冪乗 ρ", "厳密 ρ"],
  [
    ...TE8.map((r) => [8, r.mode === "both" ? "全粗" : "半粗 y", r.smoother, f4(r.power), f4(r.exact)]),
    ...TE16.map((r) => [16, r.mode === "both" ? "全粗" : "半粗 y", r.smoother, f4(r.power), f4(r.exact)]),
  ],
);
const tTable = table(
  ["構成", "スムーザ", "我々の ρ (80 サイクル)", "provable-skips の報告 ρ"],
  [
    ["全粗", "標準点 Jacobi", tRow("both", "point").rho, "—"],
    ["全粗", "記号点 (彼ら)", tRow("both", "symbol-point").rho, 1.1320],
    ["全粗", "記号線 (彼ら)", tRow("both", "symbol-line").rho, 0.2194],
    ["半粗 y", "標準点 Jacobi", tRow("y", "point").rho, "—"],
    ["半粗 y", "記号点 (彼ら)", tRow("y", "symbol-point").rho, 13.1848],
    ["半粗 y", "記号線 (彼ら)", tRow("y", "symbol-line").rho, 95.0288],
    ["全粗", "記号線 FFT (厳密)", tRow("both", "symbol-line-fft").rho, 0.2194],
    ["半粗 y", "記号線 FFT (厳密)", tRow("y", "symbol-line-fft").rho, 95.0288],
  ].map(([name, smoother, ours, theirs]) => [name, smoother, f3(ours), typeof theirs === "number" ? f3(theirs) : theirs]),
);
const gpu = (N, key) => gpuRows.find((r) => r.N === N)?.[key];
const qRow = (M) => Q.rows.find((r) => r.M === M);
const qTable = table(
  ["M", "plain (|c|)", "weighted (|c d|)"],
  Q.rows.map((r) => [r.M, sci(r.plain), sci(r.weighted)]),
);
const qEstTable = table(
  ["サンプル数", "plain MC RMSE", "重点サンプリング RMSE", "剪定推定 RMSE (M≤1024)", "oracle 相対誤差 (M=16)"],
  Q.estimators.rows.map((r) => [
    r.samples,
    sci(Math.sqrt(r.plain.mse)),
    sci(Math.sqrt(r.importance.mse)),
    sci(Math.max(...r.pruned.map((p) => Math.sqrt(p.mse)))),
    sci(r.pruned.find((p) => p.M === 16).oracle),
  ]),
);
const nfRatios = gpuRows.length > 0 ? P.sizes.map((N) => gpu(N, "naive") / gpu(N, "fused")) : [];
const minNF = nfRatios.length > 0 ? Math.min(...nfRatios) : NaN;
const maxNF = nfRatios.length > 0 ? Math.max(...nfRatios) : NaN;
const pTable = table(
  ["N", "CPU Haar 1level", "CPU Haar multi", "GPU naive", "GPU fused", "GPU D4", "GPU vec4io", "GPU shared", "GPU multi", "GPU multiPP scalar/vec4", "GPU multiPP D4"],
  P.sizes.map((N) => [
    N,
    f3(pRow(N, "haar", "1level").ms),
    f3(pRow(N, "haar", "multilevel").ms),
    gpu(N, "naive") !== undefined ? f4(gpu(N, "naive")) : "-",
    gpu(N, "fused") !== undefined ? f4(gpu(N, "fused")) : "-",
    gpu(N, "d4") !== undefined ? f4(gpu(N, "d4")) : "-",
    gpu(N, "vec4io") !== undefined ? f4(gpu(N, "vec4io")) : "-",
    gpu(N, "shared") !== undefined ? f4(gpu(N, "shared")) : "-",
    gpu(N, "multi") !== undefined ? f4(gpu(N, "multi")) : "-",
    gpu(N, "multipp") !== undefined ? `${f4(gpu(N, "multipp"))} / ${f4(gpu(N, "multippv"))}` : "-",
    gpu(N, "multippd4") !== undefined ? f4(gpu(N, "multippd4")) : "-",
  ]),
);

const sceneB = B.find((b) => b.field === "scene");
const smoothB = B.find((b) => b.field === "smooth");
const idx4096 = sceneB.budgets.indexOf(4096);
const idx16384 = sceneB.budgets.indexOf(16384);
const idx65536 = sceneB.budgets.indexOf(65536);
const iSmooth4096 = smoothB.budgets.indexOf(4096);
const sceneGain4096 = sceneB.uniformBest[idx4096] / sceneB.adaptive[idx4096].mean;
const sceneGain16384 = sceneB.uniformBest[idx16384] / sceneB.adaptive[idx16384].mean;
const sceneLoss65536 = sceneB.adaptive[idx65536].mean / sceneB.uniformBest[idx65536];
const smoothLoss4096 = smoothB.adaptive[iSmooth4096].mean / smoothB.uniformBest[iSmooth4096];
const scenePixelGain4096 = sceneB.uniformPixel[idx4096] / sceneB.adaptive[idx4096].mean;
const lastPixelWin = sceneB.budgets.reduce((k, n, i) => (sceneB.adaptive[i].mean < sceneB.uniformPixel[i] ? i : k), -1);
const pixelGains = sceneB.budgets.map((n, i) => sceneB.uniformPixel[i] / sceneB.adaptive[i].mean).filter((v) => v > 1);
const minPixelGain = Math.min(...pixelGains);
const maxPixelGain = Math.max(...pixelGains);

const bdpTable = table(
  ["場", "リーフ数", "DP MSE", "貪欲 MSE", "DP/貪欲"],
  BDP.rows.flatMap((row) =>
    row.dp
      .filter((p) => p.leaves > 1)
      .map((p) => {
        const near = row.greedy.reduce((a, b) => (Math.abs(b.leaves - p.leaves) < Math.abs(a.leaves - p.leaves) ? b : a));
        return [row.field, p.leaves, sci(p.mse), sci(near.mse), f3(p.mse / near.mse)];
      }),
  ),
);
const b2Mode = (field, key) => BN.fields.find((f) => f.field === field).modes.find((m) => m.key === key);
const b2Table = (field) => {
  const f = BN.fields.find((x) => x.field === field);
  const cols = BN.modes;
  const rows = f.modes[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b2Mode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b2Section = [
  "### B2. 単一サンプル四分木と分散予測 (pilot の代替)",
  "",
  "8 サンプルのパイロットを廃し、葉が 1 サンプルでも使える分散推定で分割・配分する。`varianceMode` (level / neighbor / neighbor-robust) と `initSamples` / `minSamplesToSplit` / `splitSamples` / `allowSingleSample` を変えた 7 モード。`neighbor` はベースブロックの隣接ブロック平均の二乗差の平均、`neighbor-robust` はその中央値。`one1` は分割時 1 点 (全葉 1 サンプル)、`one2` は 2 点、`one8` は 8 点。5 シード、予算 256–8192。",
  "",
  "**scene**",
  "",
  b2Table("scene"),
  "",
  "**smooth**",
  "",
  b2Table("smooth"),
  "",
  "**checker**",
  "",
  b2Table("checker"),
  "",
  "**読み取り**:",
  "- smooth では one2-neighbor が全予算でパイロットを上回る (256: 0.0327 vs 0.0460、8192: 0.0095 vs 0.0114)。one1-neighbor は 256 で最良 (0.0315) だが高予算では one2 が勝つ。分割時 2 点で子に n≥2 と局所分散を与えるのが効く。",
  "- scene ではパイロットが全予算で勝つ (8192: 0.0603 vs 0.0743、1.23 倍)。one2-neighbor は 256 で最も近い (0.1092 vs 0.1039) が、予算が増えると差が開く。",
  "- checker は混在で、pilot が 256/8192、one1-neighbor が 4096 (0.3167 vs 0.3268)、one8-neighbor が 2048 (0.3539) で最良。",
  "- 中央値ロバスト化は gap を縮めない (smooth 8192: 0.0100 vs 0.0102、scene 8192: 0.0700 vs 0.0710 程度で、他予算では悪化)。scene の差は外れ値ではなく、粗いベース分散マップと splitSamples=1 での局所サンプル不足に由来する。",
  "- プール分散 (one8-level) は代替にならない (smooth 8192: 0.0407)。n≥2 は原理的制約ではなく、局所分散推定の質と細かさの問題。",
].join("\n");

const b2bMode = (field, key) => BL.fields.find((f) => f.field === field).configs.find((c) => c.key === key);
const b2bTable = (field) => {
  const f = BL.fields.find((x) => x.field === field);
  const cols = BL.configs;
  const rows = f.configs[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b2bMode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b2bSection = [
  "### B2b. ベースレベルの細かさ (分散マップの局所性)",
  "",
  "B2 の単一サンプル開始で、ベースブロックを 3 (16×16) / 4 (8×8) / 5 (4×4) に変えた。ベース 1 点・分割 2 点・隣接差分散で、予算 4096–16384 (b5 はベース 1024 点が予算の 1/4 以下になる 4096 以降)。5 シード。",
  "",
  "**scene**",
  "",
  b2bTable("scene"),
  "",
  "**smooth**",
  "",
  b2bTable("smooth"),
  "",
  "**checker**",
  "",
  b2bTable("checker"),
  "",
  "**読み取り**:",
  "- b5 (4×4 ベース) は smooth と checker でパイロットを全予算で上回る (smooth 4096: 0.0079 vs 0.0155、16384: 0.0050 vs 0.0083; checker 4096: 0.2705 vs 0.3268、16384: 0.1917 vs 0.2450)。scene も 4096/8192 でパイロット以上 (0.0631/0.0603 vs 0.0704/0.0603) で、16384 だけ 0.0559 vs 0.0506 とわずかに負ける。",
  "- b3 (B2 の最良構成) は scene/checker でパイロットに負ける (checker 8192: 0.3600 vs 0.2823)。gap の原因はロバスト化や分割数ではなく、ベース分散マップの粗さだった。",
  "- b3→b4→b5 の改善は smooth/checker で単調、scene の 4096 で大きい。ベースを細かくするほど分散推定が局所的になり、エッジ近傍の過大評価が局所化される。",
  "- 注意: b5 は 4096 で予算の 25% (1024 点) をベースに使い、16384 では 6%。高予算で scene がわずかに戻るのは、細かいベースの推定ノイズか、パイロットの 8 点ローカル推定が高予算で有利になるためで、単一の原因ではない。",
  "- 含意: 単一サンプル適応ではベースレベルを予算で選ぶ (予算が許す限り細かく) ことが、ロバスト化や分割数より効く。固定の粗いベースはエッジ主体で不利。",
].join("\n");

const b2cMode = (field, key) => BF.fields.find((f) => f.field === field).configs.find((c) => c.key === key);
const b2cTable = (field) => {
  const f = BF.fields.find((x) => x.field === field);
  const cols = BF.configs;
  const rows = f.configs[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b2cMode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b2cSection = [
  "### B2c. 予算で決めるベースレベル (finest affordable base)",
  "",
  "B2b は 4096–16384 で b3/b4/b5 を比較した。ここではベースレベルを予算から決める。`baseLevel=7` を指定し、ベース点数が予算の 25% または 50% 以下になる最も細かいレベルまで自動で下げる (q25/q50)。分割 2 点・隣接差分散・ベース 1 点。予算 256–65536、10 シード。q50-s4 は同じ 50% 条件で分割を 4 点にしたもの。",
  "",
  "**scene**",
  "",
  b2cTable("scene"),
  "",
  "**smooth**",
  "",
  b2cTable("smooth"),
  "",
  "**checker**",
  "",
  b2cTable("checker"),
  "",
  "**読み取り**:",
  "- q50 は 2048 以降でパイロットを 3 場すべてで上回る (scene 16384: 0.0475 vs 0.0535、smooth: 0.0040 vs 0.0083、checker: 0.1641 vs 0.2438)。256/512/1024 では checker でパイロットに負ける (512: 0.4376 vs 0.3964) が、smooth では大差で勝つ (512: 0.0193 vs 0.0430)。",
  "- q50 は q25 より 512/2048/8192/32768 で良い。これはベース予算の 50% まで許すことで、512 では b4 (256 点)、2048 では b5 (1024 点)、8192 では b6 (4096 点)、32768 では b7 (16384 点) が使えるため。16384/65536 では q25 と同じベース (b6/b7) になり、差がない。",
  "- q50-s4 は scene の 16384 でわずかに良い (0.0449 vs 0.0475) が、smooth/checker の多くの予算で悪い。分割 2 点が総合で最良。",
  "- 含意: 単一サンプル適応では、固定の b5 ではなく「予算の 50% までベースに使う最も細かいベースレベル」が実用的。低予算の checker だけはパイロットの方が良いので、2048 未満は用途に応じて使い分ける。",
  "",
  "再現: `node run-all.mjs` (results/expB_finestbase.json, results/figB_finestbase_*.svg)。",
].join("\n");

const b3dMode = (field, key) => B3D.fields.find((f) => f.field === field).configs.find((c) => c.key === key);
const b3dAt = (field, key, budget) => {
  const c = b3dMode(field, key);
  return c.rmse[c.budgets.indexOf(budget)];
};
const b3dTable = (field) => {
  const f = B3D.fields.find((x) => x.field === field);
  const cols = B3D.configs;
  const rows = f.configs[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b3dMode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b3dSection = [
  "### B3D. 3D オクトリー適応サンプリング",
  "",
  "B2 の 2D 結果を 3D に拡張した。64^3 の真値に対し、smooth / scene / checker の合成 3D 場で予算 1024–65536、5 シード。pilot はベース 8 点・予算適応ベース、one-q50 はベース 1 点・分割 2 点・隣接差分散・ベース予算 50% 以下、one-q50-s4 は同じ分割 4 点、one-n8-q50-s2 はベース 8 点・分割 2 点。`adaptiveRender3D` のガードは `initSamples` を含めるため、全 config が同じベースサンプル数を使うようにしてある。",
  "",
  "**scene**",
  "",
  b3dTable("scene"),
  "",
  "**smooth**",
  "",
  b3dTable("smooth"),
  "",
  "**checker**",
  "",
  b3dTable("checker"),
  "",
  "**読み取り**:",
  `- smooth では one-q50 が全予算で最良 (65536: ${f4(b3dMode("smooth", "one-q50").rmse.at(-1))} vs pilot ${f4(b3dMode("smooth", "pilot").rmse.at(-1))})。2D の単一サンプル + 細かいベースは 3D 滑らかな場でも効く。`,
  `- scene では one-q50-s4 が 4096–32768 で最良 (32768: ${f4(b3dAt("scene", "one-q50-s4", 32768))} vs pilot ${f4(b3dAt("scene", "pilot", 32768))})、65536 では one-q50 が最良 (${f4(b3dMode("scene", "one-q50").rmse.at(-1))} vs pilot ${f4(b3dMode("scene", "pilot").rmse.at(-1))})。分割 2/4 の使い分けは予算依存。`,
  `- checker では pilot が 32768 まで最良 (32768: ${f4(b3dAt("checker", "pilot", 32768))} vs one-q50 ${f4(b3dAt("checker", "one-q50", 32768))}) で、one-n8-q50-s2 が 65536 でのみ逆転する (${f4(b3dMode("checker", "one-n8-q50-s2").rmse.at(-1))} vs ${f4(b3dMode("checker", "pilot").rmse.at(-1))})。単一ベースの one-q50 は全予算で最も悪い。`,
  "- 含意: 2D の「予算が許す限り細かいベース + 単一サンプル」は 3D の smooth/scene には転移するが、斜めの不連続面が多い checker では不十分。3D ではベース 8 点か pilot が必要で、単一ベースだけでは場に依存した性能になる。2D の finest-base 規則は必要条件だが 3D では十分条件ではない。",
  "",
  "再現: `node run-all.mjs` (results/expB3d.json, results/figB3d_*.svg)。",
].join("\n");

const b3dSweepMode = (field, key) => B3DS.fields.find((f) => f.field === field).configs.find((c) => c.key === key);
const b3dSweepAt = (field, key, budget) => {
  const c = b3dSweepMode(field, key);
  return c.rmse[c.budgets.indexOf(budget)];
};
const b3dSweepTable = (field) => {
  const f = B3DS.fields.find((x) => x.field === field);
  const cols = B3DS.configs;
  const rows = f.configs[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b3dSweepMode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b3dBaseSweepSection = [
  "### B3D-2. ベースサンプル数のスイープ (1/2/4/8, split 2)",
  "",
  "B3D の 4 構成から pilot と one-q50-s4 を除き、分割 2 点を固定してベースサンプル数だけを 1/2/4/8 に変えた。全 config は `initSamples` を含むベース予算ガードで、ベース予算を 50% 以下に抑える。",
  "",
  "**scene**",
  "",
  b3dSweepTable("scene"),
  "",
  "**smooth**",
  "",
  b3dSweepTable("smooth"),
  "",
  "**checker**",
  "",
  b3dSweepTable("checker"),
  "",
  "**読み取り**:",
  `- smooth では one-n1-q50-s2 が全予算で最良 (65536: ${f4(b3dSweepMode("smooth", "one-n1-q50-s2").rmse.at(-1))} vs one-n4 ${f4(b3dSweepMode("smooth", "one-n4-q50-s2").rmse.at(-1))})。scene でも one-n1 が全予算で最良 (65536: ${f4(b3dSweepMode("scene", "one-n1-q50-s2").rmse.at(-1))} vs one-n8 ${f4(b3dSweepMode("scene", "one-n8-q50-s2").rmse.at(-1))})。2D の単一ベース規則は smooth/scene では強い。`,
  `- checker では one-n1 が全予算で最悪。one-n8 が 1024 / 2048 / 8192 / 16384 / 65536 で最良、one-n4 が 4096 / 32768 で最良 (65536: ${f4(b3dSweepMode("checker", "one-n8-q50-s2").rmse.at(-1))} vs one-n4 ${f4(b3dSweepMode("checker", "one-n4-q50-s2").rmse.at(-1))}、32768: ${f4(b3dSweepAt("checker", "one-n4-q50-s2", 32768))} vs one-n8 ${f4(b3dSweepAt("checker", "one-n8-q50-s2", 32768))})。one-n2 は最良にならない。`,
  `- pilot は 32768 まで checker で最良 (32768: ${f4(b3dAt("checker", "pilot", 32768))} vs one-n4 ${f4(b3dSweepAt("checker", "one-n4-q50-s2", 32768))} / one-n8 ${f4(b3dSweepAt("checker", "one-n8-q50-s2", 32768))}) で、one-n8 は 65536 でのみ逆転する (${f4(b3dSweepMode("checker", "one-n8-q50-s2").rmse.at(-1))} vs pilot ${f4(b3dMode("checker", "pilot").rmse.at(-1))})。`,
  "- 含意: checker の最適ベース数は予算依存で、4 と 8 の交互になる。n1 は smooth/scene には有効だが checker には不十分で、単一のベース数では 3 場すべてを支配できない。4 vs 8 の選択と、低予算で pilot を使うかどうかの判断が残る。",
  "",
  "再現: `node run-all.mjs` (results/expB3d_base_sweep.json, results/figB3d_base_*.svg)。",
].join("\n");

const b3dSplitMode = (field, key) => B3DSS.fields.find((f) => f.field === field).configs.find((c) => c.key === key);
const b3dSplitAt = (field, key, budget) => {
  const c = b3dSplitMode(field, key);
  return c.rmse[c.budgets.indexOf(budget)];
};
const b3dSplitTable = (field) => {
  const f = B3DSS.fields.find((x) => x.field === field);
  const cols = B3DSS.configs;
  const rows = f.configs[0].budgets.map((n, i) => `| ${n} | ${cols.map((k) => b3dSplitMode(field, k).rmse[i].toFixed(4)).join(" | ")} |`);
  return `| N | ${cols.join(" | ")} |\n| --- | ${cols.map(() => "---").join(" | ")} |\n${rows.join("\n")}`;
};
const b3dSplitSweepSection = [
  "### B3D-3. ベース 4/8 × 分割 2/4",
  "",
  "B3D-2 の split 2 固定を緩め、ベース 4/8 に対して分割 2/4 を比較した。ベース 1/2 は B3D-2 の結果を使い、ここでは checker の中予算と scene の分割コストに効く 4/8 だけを見る。",
  "",
  "**scene**",
  "",
  b3dSplitTable("scene"),
  "",
  "**smooth**",
  "",
  b3dSplitTable("smooth"),
  "",
  "**checker**",
  "",
  b3dSplitTable("checker"),
  "",
  "**読み取り**:",
  `- scene では split 4 が split 2 より全予算で良い (n8-s4 65536: ${f4(b3dSplitMode("scene", "one-n8-q50-s4").rmse.at(-1))} vs n8-s2 ${f4(b3dSplitMode("scene", "one-n8-q50-s2").rmse.at(-1))})。ただし n1/s2 の one-q50 は 65536 で 0.0373 と、n4/n8 の split 4 より良い。`,
  `- smooth では n4-s2 が全予算で最良 (65536: ${f4(b3dSplitMode("smooth", "one-n4-q50-s2").rmse.at(-1))} vs n4-s4 ${f4(b3dSplitMode("smooth", "one-n4-q50-s4").rmse.at(-1))})。split 4 は smooth では基本的に不利 (n8 32768 のみ n8-s4 が 0.0081 で n8-s2 0.0082 を僅差で上回る)。`,
  `- checker では n8-s4 が 1024–32768 で最良 (32768: ${f4(b3dSplitAt("checker", "one-n8-q50-s4", 32768))} vs n8-s2 ${f4(b3dSplitAt("checker", "one-n8-q50-s2", 32768))} / n4-s2 ${f4(b3dSplitAt("checker", "one-n4-q50-s2", 32768))})。65536 では n8-s2 が最良 (0.3420 vs n8-s4 0.3457) で、split 4 の利得は予算とともに消える。`,
  "- 含意: ベース 8 / 分割 4 は checker の中予算 (32768 まで) で最良の組み合わせ、65536 ではベース 8 / 分割 2 が勝つ。scene は split 4 が有利、smooth は split 2 が有利で、場と予算で分割数も変える必要がある。n1/s2 の smooth/scene 優位は残るため、次に必要なのは n1 vs n8 と split 2 vs 4 を安い統計で選ぶ選択器か、予算別の固定規則。",
  "",
  "再現: `node run-all.mjs` (results/expB3d_split_sweep.json, results/figB3d_split_*.svg)。",
].join("\n");

const b3dSelectorField = (field) => B3DSelector.fields.find((f) => f.field === field);
const b3dSelectorTable = (field) => {
  const f = b3dSelectorField(field);
  const rows = f.selector.map((s) => `| ${s.budget} | ${s.choice} | ${f4(s.rmse)} | ${f4(s.oracle)} | ${s.oracleGap.toFixed(5)} |`);
  return `| N | choice | selector | oracle | gap |\n| --- | --- | --- | --- | --- |\n${rows.join("\n")}`;
};
const b3dSelectorMaxGap = Math.max(...B3DSelector.fields.flatMap((f) => f.selector.map((s) => s.oracleGap)));
const b3dSelectorSection = [
  "### B3D-4. 64 サンプルプローブによる選択",
  "",
  "B3D-3 の固定 config から選ぶため、4×4×4 = 64 点のプローブで 0.25 超の隣接差の割合 (bigFraction) を測る。smooth/scene は 0、checker は 0.41–0.69 で、閾値 0.1 で完全に分かれる。low-frequency は n1/s2 (55% base cap)、high-frequency は pilot (<=16384)、n8/s4 (32768)、n8/s2 (51% cap, 65536) を使う。64 点を予算から引くため、65536 では 50% cap のままだとベース格が 16^3→8^3 (n1 は 32^3→16^3) に落ちるので、51%/55% の probe-safe cap を使う。",
  "",
  "**scene**",
  "",
  b3dSelectorTable("scene"),
  "",
  "**smooth**",
  "",
  b3dSelectorTable("smooth"),
  "",
  "**checker**",
  "",
  b3dSelectorTable("checker"),
  "",
  "**読み取り**:",
  `- プローブ値は scene ${f4(b3dSelectorField("scene").probeBigFraction)}、smooth ${f4(b3dSelectorField("smooth").probeBigFraction)}、checker ${f4(b3dSelectorField("checker").probeBigFraction)} で、閾値 0.1 は smooth/scene と checker を完全に分ける。`,
  `- selector は全予算・全場で oracle との差が最大 ${f4(b3dSelectorMaxGap)} (scene 4096: ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).rmse)} vs ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).oracle)}) で、3e-3 以内の near-oracle。smooth はほぼ oracle、checker は 1024–65536 で 0.0000–0.0012 の差。`,
  `- low-frequency の 4096/32768 は n1/s2 を使うため、oracle の pilot/n8-s4 より 0.0017–0.0024 高いが、smooth は oracle と同等。high-frequency は 32768 で n8-s4 (0.3715 vs 0.3714)、65536 で n8/s2 51% cap (0.3421 vs 0.3420) とほぼ oracle。`,
  "- 含意: 64 点のプローブで場の regime を選ぶだけなら安く、budget rule と probe-safe base cap を組み合わせれば near-oracle に到達する。51/55% cap は 65536 のベース格低下を避ける実装上の必須条件。残るのは low-frequency の 4096/32768 scene ギャップと、real/volumetric 3D 場への汎化。",
  "",
  "再現: `node run-all.mjs` (results/expB3d_selector.json, results/figB3d_selector_*.svg)。",
].join("\n");

const b3dProbeField = (field) => B3DProbe.fields.find((f) => f.field === field);
const b3dProbeTable = (field) => {
  const f = b3dProbeField(field);
  const rows = f.selector.map((s) => `| ${s.budget} | ${s.choice} | ${f4(s.rmse)} | ${f4(s.oracle)} | ${s.oracleGap.toFixed(5)} |`);
  return `| N | choice | selector | oracle | gap |\n| --- | --- | --- | --- | --- |\n${rows.join("\n")}`;
};
const b3dProbeMaxGap = Math.max(...B3DProbe.fields.flatMap((f) => f.selector.map((s) => s.oracleGap)));
const b3dProbeScene1024 = b3dProbeField("scene").selector.find((s) => s.budget === 1024);
const b3dProbeSection = [
  "### B3D-5. スケール不変プローブによる 2 レジーム選択",
  "",
  "B3D-4 の bigFraction は絶対閾値なので radiance scale に弱い。4×4×4 = 64 点プローブで、隣接差の中央値をプローブの range で割った `edgeMedianRatio` を追加する。scene ~0.037 / smooth ~0.275 / checker ~1.000 で、閾値 0.15/0.5 が piecewise-smooth / smooth / high-frequency を分ける。piecewise-smooth は n1/s4-55 (65536 未満) と n1/s2-55 (65536)、smooth は n1/s2-55、high-frequency は pilot (<=16384)、n8/s4 (32768)、n8/s2-51 (65536) を選ぶ。64 点控除時の 51/55% cap は維持。",
  "",
  "**scene**",
  "",
  b3dProbeTable("scene"),
  "",
  "**smooth**",
  "",
  b3dProbeTable("smooth"),
  "",
  "**checker**",
  "",
  b3dProbeTable("checker"),
  "",
  "**読み取り**:",
  `- プローブは scene bf ${f4(b3dProbeField("scene").probeBigFraction)} / med ${f4(b3dProbeField("scene").probeEdgeMedianRatio)}、smooth ${f4(b3dProbeField("smooth").probeBigFraction)} / ${f4(b3dProbeField("smooth").probeEdgeMedianRatio)}、checker ${f4(b3dProbeField("checker").probeBigFraction)} / ${f4(b3dProbeField("checker").probeEdgeMedianRatio)} で、median 0.15/0.5 が 3 レジームを分ける。0.25 超の bigFraction は scene ${f4(b3dProbeField("scene").probeBigFraction)} / smooth ${f4(b3dProbeField("smooth").probeBigFraction)} / checker ${f4(b3dProbeField("checker").probeBigFraction)} のまま。`,
  `- selector は全予算・全場で oracle との差が最大 ${f4(b3dProbeMaxGap)} (scene 1024: ${f4(b3dProbeScene1024.rmse)} vs ${f4(b3dProbeScene1024.oracle)}) で near-oracle。scene は 1024–32768 で n1/s4-55、65536 で n1/s2-55 を選ぶ。smooth は n1/s2-55 でほぼ oracle、checker は pilot/n8-s4/n8-s2-51 で 0.0000–0.0012。`,
  "- スケール 0.25/0.5/1/2 のプローブでも 3 場のレジームは不変 (scene piecewise-smooth、smooth smooth、checker high-frequency)。絶対 bigFraction ではなく median/range を使うことで、radiance scale に依存しない判定になる。",
  "- 含意: B3D-4 の near-oracle 性を保ちつつ、scene の 4096/32768 ギャップを閉じ、scale 摂動に強い。残るのは real/volumetric 3D への汎化と、high-frequency での n1 vs n8 / split 2 vs 4 の選択。",
  "",
  "再現: `node run-all.mjs` (results/expB3d_probe_selector.json, results/figB3d_probe_*.svg)。",
].join("\n");

const report = `# 実験結果

\`node run-all.mjs\` により自動生成。擬似乱数は mulberry32 で固定されているため、すべての数値は再現可能。
詳細な生データは results/expA.json ... results/expI.json、results/expB_finestbase.json、results/expB3d.json、results/expB3d_base_sweep.json、results/expB3d_split_sweep.json、results/expB3d_selector.json、および results/expB3d_probe_selector.json。

## A. 非線形ウェーブレット近似

256×256 の放射輝度場を周期境界で 6 レベル分解し、最粗レベルの近似係数 (4×4) を残した上で、詳細係数のうち大きいものから M 個だけ残して再構成した。

### 誤差減衰指数 (M ∈ [64, 8192] の log-log 傾き)

${slopeTable}

理論: f ∈ B^s_2 なら最良 M 項近似の L2 誤差は M^{-s/2} で減衰する。Daubechies-2 は Haar より 1 次高い消滅モーメントを持つため、滑らかな場では指数が 0.5 改善するはずである。

### 選んだ M での相対 L2 誤差

${approxTable}

**読み取り**: 滑らかな場では D4 の方が明確に速く減衰する (指数 −${f2(-A.slopes["smooth/d4"])}) のに対し、Haar は −${f2(-A.slopes["smooth/haar"])} にとどまる。エッジだらけの checker では両者とも −0.3〜−0.4 で、次数を上げても改善しない。scene はその中間 (−${f2(-A.slopes["scene/haar"])} / −${f2(-A.slopes["scene/d4"])}) で、不連続曲線とテクスチャが支配的であることを反映している。

## B. 適応 Haar サンプリング

最終解像度 128×128、真値 512×512 に対する RMSE。予算 N は f の評価回数。各値は 5 シードの平均 ± 標準偏差。ベースラインの "best uniform" は各 N で最良の固定解像度レベルを選んだもの (オラクル相当) で、固定解像度法に有利な比較。

${bSections}

**読み取り**:
- 画素レベルの一様サンプリングと比べると、適応法は N=4096 で RMSE が ${f2(scenePixelGain4096)} 分の 1 (scene)。エッジにサンプルを集中させる効果が明確に出ている。
- オラクル固定解像度との比較では scene では N=4096: ${f3(sceneGain4096)} 倍, N=16384: ${f3(sceneGain16384)} 倍と勝つ (1 より大きいほど適応法が良い) が、N=65536 では ${f3(sceneLoss65536)} 倍と負ける。滑らかな場では N=4096 で ${f2(smoothLoss4096)} 倍負ける。滑らかな場では「細かい格子に薄くサンプルする」方がバイアスが小さく、分散推定 (n≥2 が必要) に基づく適応はその領域に到達しにくい。
- 高予算 (N=65536) では一様画素法が適応法をわずかに上回る (${f4(sceneB.adaptive[idx65536].mean)} vs ${f4(sceneB.uniformPixel[idx65536])})。細部が至る所にある場では均等割り当てが最適に近づくため。
- それでも適応法は N ≤ ${sceneB.budgets[lastPixelWin]} の範囲では一様画素法より良く (${f2(minPixelGain)}〜${f2(maxPixelGain)} 倍の改善)、固定解像度オラクルとほぼ同等。
- オラクル分散での厳密 DP 剪定と同じリーフ数の貪欲分割はほぼ一致する (比 1.000、scene の 304 リーフで DP が 10% 良いのみ)。貪欲分割則はオラクル設定でほぼ最適で、smooth 場のギャップは分割則ではなく推定側の問題だと再確認できる。

${bdpTable}可視化: \`scene_adaptive_N4096.pgm\` (適応, 400 リーフ) と \`scene_ground_truth.pgm\`。

${b2Section}

${b2bSection}

${b2cSection}

${b3dSection}

${b3dBaseSweepSection}

${b3dSplitSweepSection}

${b3dSelectorSection}

## C. 多重解像度制御変量

μ = ∫f を推定する。粗い近似 g (レベル j の Haar 射影) に対して μ = μ_g + E[f−g]。
- **exact control**: g と μ_g が既知 (キャッシュ済みの粗フレームなど)。理論分散比は (1−ρ²)(N0+N)/N。
- **estimated control**: ブロック平均 m_b を N0 サンプルから推定し μ_g_hat = mean(m_b) とする。推定誤差は残差と負に相関するため、コストを払ってもなお分散が減る。

N=4096, N0=1024, 300 シード。分散比は 1 未満でプラスの改善。

${cTable}

**読み取り**:
- exact control は理論値と数 % 以内で一致する (比較は一様 MC のサンプル数が多い分を補正した (N0+N)/N 倍で行っている)。
- estimated control は j≤4 で exact にかなり近い (j=3: ${f4(C.varRatioEstimated[3])} vs ${f4(C.varRatioExact[3])})。ブロック平均が両方の項に逆符号で入り、推定誤差が相殺されるためである。
- j=5 では N0 がブロックあたり 1 サンプルになり、粗い平均の推定が雑になって劣化する (${f4(C.varRatioEstimated[5])})。
- 実用上の含意: 粗いフレームや低次近似の積分が既に手に入っているなら、制御変量はほぼタダで (1−ρ²) の分散削減になる。単発でも j≤4 程度なら 2 倍前後の分散削減が期待できる。

## D. ウェーブレット収縮 (デノイズ)

128×128 の scene 画像に iid ガウス雑音 σ を加え、詳細係数だけをしきい値処理した。表の値は MSE/σ² (小さいほど良い)。τ はしきい値。

### Haar

${dTable("haar")}

### Daubechies-2

${dTable("d4")}

**読み取り**:
- SURE しきい値はオラクルとほぼ一致する (σ=0.05, Haar: SURE ${f3(dRatio("haar", 0.05, "sureSoft"))} ×oracle)。真値を知らずにほぼ最適な τ を選べている。
- universal threshold (τ = σ√(2 ln P) ≈ 4.39σ) は soft で過平滑化する (σ=0.05, Haar でオラクルの ${f2(dRatio("haar", 0.05, "universalSoft"))} 倍)。最適 τ は ${f2(dRow("haar", 0.05).tauOracleOverSigma)}σ 程度で、理論値 4.39σ よりかなり小さい。
- Haar は D4 より良い (σ=0.05 のオラクル: ${f3(dRow("haar", 0.05).oracleSoft / 0.05 ** 2)} vs ${f3(dRow("d4", 0.05).oracleSoft / 0.05 ** 2)})。scene は局所的なエッジ・テクスチャが支配的で、D4 の広いサポートは有利でない。
- レンダリングへの含意: モンテカルロ雑音の分散 σ² が局所で推定できれば、SURE でしきい値を自動決定できる。ただし本実験は iid ガウス雑音を仮定しており、実際の MC 雑音は分散が未知で、画素間の相関もありうる。

## E. スケール別エネルギー減衰

レベル lev の詳細エネルギー E_lev を log10 E 対 lev で回帰し、E ∝ 2^{e·lev} の指数 e を測った (lev ごとにサポートが 2 倍)。理論: 滑らかな場は e = 2p (Haar 2, D4 4)、エッジ支配の場は e = 1。

${eTable}

**読み取り**:
- 解析場で予測を確認: smoothPeriodic は Haar ${f2(eRow("smoothPeriodic", "haar").exponent)} (理論 2)、D4 ${f2(eRow("smoothPeriodic", "d4").exponent)} (理論 4)。planeEdge は ${f2(eRow("planeEdge", "haar").exponent)} / ${f2(eRow("planeEdge", "d4").exponent)} (理論 1)。
- D4 は ${f2(eRow("smoothPeriodic", "d4").exponent)} で理論値 4 にほぼ一致する。以前の解析場 (非周期ガウス) では 3.14 だったが、診断の結果、原因は漸近域の短さではなくトーラス境界での微分不連続だった (帯域制限された正弦波では 4.00)。詳細は \`results/diagnostics.md\`。
- 放射輝度場は中間的: smooth は滑らか寄り (${f2(eRow("smooth", "haar").exponent)} / ${f2(eRow("smooth", "d4").exponent)})、checker はエッジ寄り (${f2(eRow("checker", "haar").exponent)} / ${f2(eRow("checker", "d4").exponent)})、scene は混合 (${f2(eRow("scene", "haar").exponent)} / ${f2(eRow("scene", "d4").exponent)})。係数数え上げのヒューリスティックは解析場では定量的一致し、複合的な場では「有効指数」として振る舞う。

## F. 4次元ライトフィールド

テクスチャ平面のライトフィールド L(s,t,u,v) = T(s + a u, t + a v) (a = 0.5) を 32×32×16×16 でサンプルし、Haar で 4 次元分解した。比較として 2D 画像と、視点に依存しない diffuse ライトフィールド L = g(s,t) も測った。

${fTable}

指数は M ∈ [256, 16384] の log-log 傾き。

**読み取り**:
- せん断テクスチャの 4D ライトフィールドは ${f3(F.slopes.lightfield4d)} で、エッジ支配の理論値 −1/6 ≈ −0.167 に近い。2D の ${f2(F.slopes.image2d)} と比べてスパース性が大きく悪化する (2D の値は同じ M 範囲での参照で、A の表の −0.80 とはフィット範囲が違うため直接は比較できない)。
- diffuse ライトフィールドは ${diffuseExact !== null ? `M=${diffuseExact} で厳密に表現できる` : "非常に早く収束する"}。角度的に変化しない信号の実効次元は 2 で、名目次元 4 ではない。
- 含意: ウェーブレットをそのまま 4D に適用すると、視差 (せん断) が座標軸と整合しないため効率が落ちる。視差補償 (せん断した基底) や階層的な視差分割が本質的で、ライトフィールド圧縮・レンダリングの計算量削減の理論的根拠になる。

### せん断整列 (視差補償)

真の視差 0.5 を持つライトフィールドをせん断 b で再標本化した。

${fsTable}

**読み取り**:
- b=0 で指数 ${f3(fsRow(0).slope)} (実験 F と同じ)。真の視差 b=0.5 で場は視点非依存になり、M=1024 で厳密になる。
- 部分的なせん断 (b=0.25, 0.75) は指数をほとんど改善しない (${f3(fsRow(0.25).slope)}, ${f3(fsRow(0.75).slope)})。残差のせん断は軸整列ウェーブレットにとって同じ難しさを持つため。
- 含意: 視差補償は正確に整列したときだけ劇的に効く。実用上は視差をウェーブレットのスケールに量子化するか、せん断した基底そのものを使う必要がある。
- 角度スライス (各空間点の 16×16) の実効ランクは、視点非依存 (b=0.5) で ${f2(arRow(0.5).meanRank)}、視差あり (b=0) で平均 ${f2(arRow(0).meanRank)} (最大 ${arRow(0).maxRank}) /16。角度方向の低ランク性も視差がないときだけ成り立つ。

### 遮蔽付きライトフィールド (2 層)

前景オブジェクト (視差 aF) が背景 (視差 aB) を隠す 2 層のライトフィールド。

${foTable}

- 単層では指数 −0.19〜−0.27 だが、遮蔽を入れると −0.17〜−0.18 にわずかに悪化する。2 つの視差が混ざり、4 次元の遮蔽境界が加わるため。
- 劣化は穏やかで、遮蔽はスパース性を破壊しない (指数のオーダーは変わらない)。

### 層数を増やすと

${fmlTable}

- 層が増えるほど指数は平坦化し、3–4 層で −0.167 ≈ −1/6 に飽和する。これは 4 次元のエッジ支配の理論値そのもの。
- 単層 (−0.213) では滑らかな領域が支配的だが、視差層と遮蔽境界が増えると最悪ケースの指数に漸近する。
- 含意: 複数視差の混在は「最悪ケースへの飽和」として現れ、層数をこれ以上増やしても指数的には悪化しない。
- 層別整列 (前景・背景をそれぞれの視差で整列し、マスクと合わせて同じ総予算で符号化) は単純 M 項に勝てない (M=4096 で gain ${f2(FLW.rows[FLW.rows.length - 1].gain)})。層に分けると各層は安くなるが、遮蔽マスクが 4 次元の境界を持ち高価なため。

## G. Wavelet Integral Skipping

詳細ウェーブレットは積分で消える: ∫ψ = 0 なので ∫f = ∫(任意レベルの Haar 近似)。したがって積分推定では詳細係数をすべて省略できる。この消滅恒等式を数値的に検証し、ブロック平均積分の分散削減を測った。

### 消滅恒等式 (256² 画像、ランダムに半分の詳細を残す操作 × 100)

| 基底 | max abs ΔI |
| --- | --- |
| haar | ${gIdentity("haar").toExponential(2)} |
| d4 | ${gIdentity("d4").toExponential(2)} |

### ブロック平均積分の分散 (N=${G.N}, ${G.seeds} シード)

${gTable}

**読み取り**:
- 詳細をランダムに残しても積分は 1e-14 以下で不変。積分に対する詳細の寄与は厳密にゼロで、省略は近似ではなく恒等式である。
- ブロック平均積分の分散は理論 (1−ρ²) とほぼ一致し、レベル 5 で約 ${f3(G.varRatio[5])} 倍まで下がる。
- 実測が理論よりやや大きいのは、ブロックあたりのサンプル数が多項分布でゆらぎ E[1/n_b] > 1/E[n_b] になることと、シード数有限の分散推定誤差による。
- 積分に対してはバイアスが厳密にゼロなので、画像再構成 (実験 B) と違い「細かく分割するほど良い」。分散だけを考えればよい。

## H. Wavelet Residual Rendering

8 フレームのパン映像 (128²、1 フレームあたり 0.005 / 0.02 の移動) を、前フレームのウェーブレット係数を再利用し、フレーム間残差の大きい M 個の係数だけ再計算して描画した。同じ再計算数で独立にレンダリングした場合と比較する。

- independent: 各フレームを M 項近似
- anchored: 前フレームの真値 + 残差の有意係数
- recursive: 前フレームの再構成 + 残差の有意係数 (実際のデコーダ側)

${hTable}

**読み取り**:
- 遅い動き (0.005/frame) では残差がスパースで、10% の係数で anchored 誤差は独立レンダリングの ${f2(hRow(0.005, "haar", 0.1, "independent") / hRow(0.005, "haar", 0.1, "anchored"))} 分の 1 (Haar: ${sci(hRow(0.005, "haar", 0.1, "anchored"))} vs ${sci(hRow(0.005, "haar", 0.1, "independent"))})。
- 速い動き (0.02/frame) では小さい係数予算で逆転する (5% で anchored は独立の ${f2(hRow(0.02, "haar", 0.05, "anchored") / hRow(0.02, "haar", 0.05, "independent"))} 倍悪い)。残差に有意係数が増え、前フレームの係数を残すことが誤差になる。
- ただし予算が増えると残差法が勝つ: Haar では 20% で速い動きでも勝つ (${sci(hRow(0.02, "haar", 0.2, "anchored"))} vs ${sci(hRow(0.02, "haar", 0.2, "independent"))}) が、D4 では 20% でもまだ負ける (${sci(hRow(0.02, "d4", 0.2, "anchored"))} vs ${sci(hRow(0.02, "d4", 0.2, "independent"))})。勝敗は「動き」と係数予算の比で決まる。
- recursive は anchored よりやや悪いが同傾向。8 フレーム程度では誤差の蓄積は限定的。
- 含意: 残差レンダリングは時間的コヒーレンスが高い場面 (小さなカメラ移動、静的なライティング) で有効。動きが大きい場面ではキーフレーム再初期化や動き補償と組み合わせる必要がある。

### キーフレーム再初期化 (recursive 連鎖)

k フレームごとに独立レンダリングでリセットし、それ以外は前フレームの再構成 + 残差で更新した。

${hKfTable}

**読み取り**:
- 遅い動きでは再利用が最良で、キーフレームは害 (5%: k=8 の ${sci(kfError(0.005, "haar", 0.05, 8))} に対し k=1 は ${sci(kfError(0.005, "haar", 0.05, 1))})。
- 速い動きでは逆で、キーフレームが回帰を解消する (5%: k=8 の ${sci(kfError(0.02, "haar", 0.05, 8))} → k=2 で ${sci(kfError(0.02, "haar", 0.05, 2))}、k=1 で ${sci(kfError(0.02, "haar", 0.05, 1))})。
- ただし速い動きでは k=1 (再利用しない) が最良で、k=2 でも独立には届かない。最適な間隔は動きと係数予算に依存する。
- 含意: キーフレームは「回帰を消す」が「再利用の利得も消す」トレードオフである。

残差の有意性から間隔を選ぶ適応規則 (残差ノルム比が θ を超えたらキーフレーム) を測った:

${hAdaptTable}

- θ=0.2 の 1 つの規則で、遅い動きでは最良の固定 k (再利用) を、速い動きでは k=1 (毎フレーム独立) を自動的に選び、全設定で最良の固定 k とほぼ一致する。
- θ を小さくすると過剰にキーフレーム化する (θ=0.05 は遅い動きでも独立に近づく)。
- 注意: 判定に現フレームの残差ノルムを使っている。実システムでは前フレームの残差比や低解像度プレビューで代用する必要がある (この一定速度のパンではほぼ同じ判定になる)。動きに応じて k を選ぶ適応的な間隔決定が次の課題。

## I. Wavelet × Multigrid (周期 2D ポアソン)

−Δu = f を周期トーラス上で 5 点差分により N=128 で解いた (f = A u*、零平均部分空間)。相対残差 1e-8 で停止。

${iTable}

**読み取り**:
- Jacobi は 3000 反復でも残差 3e-3 にしか届かない。
- CG は 95 反復。対角ウェーブレット前処理で Haar ${iRow("pcg-haar").iterations}、D4 ${iRow("pcg-d4").iterations} と改善し、消滅モーメントが多いほど有効という理論と整合する。
- 幾何マルチグリッド (V サイクル) は双一次転送 ${iRow("mg-bilinear").iterations}、Haar 転送 ${iRow("mg-haar").iterations} 反復。ウェーブレット転送は標準の双一次にほぼ匹敵する。
- MGPCG は ${iRow("mgpcg").iterations} 反復で最速。
- 落とし穴の記録: 前処理の重みを理論形 2^{2j} と推測して実装すると 835 反復に悪化した。この離散化では対角はスケールとともに減少し、厳密な対角を数値的に求める必要がある。演算子の正規化 (h² 因子) に依存する定数は要注意。

### スムーザ重み ω の掃引 (cross-repo 検証)

provable-skips の LFA 解析は 2 段グリッドの最適スムーザ重みを σ=0.8 と報告している (平滑化単体の最適は 2/3)。こちらの V サイクルで ω を掃引した:

${ioTable}

**読み取り**: ω=0.8 が最良 (双一次 ${ioRow("bilinear", 0.8).iterations}、Haar ${ioRow("haar", 0.8).iterations}) で、既定の 2/3 (${ioRow("bilinear", 2 / 3).iterations}, ${ioRow("haar", 2 / 3).iterations}) より 1〜2 割良い。ω=1 は発散する。LFA の 2 段最適値が V サイクルでも有効であることを確認した。

### 変係数・異方性ポアソン (N=64)

−∇·(a∇u) = f を面係数で離散化。a は (i) 滑らかに変化、(ii) 1000:1 の高コントラスト、(iii) 1:1e-3 の異方性。ウェーブレット前処理は厳密な定数係数対角を a の局所平均でスケールしたもの。

${ivcTable}

**読み取り**:
- 滑らかな a: CG 241 反復 → PCG-D4 54、MG 13、MGPCG 9。ウェーブレット前処理は約 4.5 倍効く。
- 高コントラスト: CG 1155 → PCG-Haar 325 だが PCG-D4 は収束しない (3000 回で残差 5.7e-5)。D4 の広いサポートが不連続係数と相性が悪い。MG-Haar 41 は MG-bilinear 67 より良く、ウェーブレット転送の利点が見える。MGPCG 21。
- コントラストを振ると Haar 転送の優位がはっきりする:

${icTable}

  C=1 では同等 (12/13) だが、C≥10 で Haar が約 1.6–1.7 倍良い。不連続係数では双一次補間が粗い格子で係数を平滑化してしまい、区分定数の Haar の方が整合するため。
- 異方性: CG 21 が最良 (右辺が滑らかなため)。PCG は 141–156 と悪化し、MG はどちらの転送でも未収束 (100 回)。点スムーザ・等方的前処理は異方性に効かないという古典的結果と一致する。MGPCG 47 が辛うじて収束。
- 線スムーザ (x 方向の厳密解) を入れると異方性の MG は 100 回未収束から **2 回収束**に変わる (両転送)。高コントラストでも ${ivcRow("high contrast 1000:1", "mg-bilinear").iterations}→${ivcRow("high contrast 1000:1", "mg-line-bilinear").iterations} (双一次)、${ivcRow("high contrast 1000:1", "mg-haar").iterations}→${ivcRow("high contrast 1000:1", "mg-line-haar").iterations} (Haar) と改善する。点スムーザの限界が異方性の原因だったことが確定した。

### 真のウェーブレット粗空間 MG (WMG)

Haar 近似空間を粗空間とし、係数空間で A_hat = W A W^T、粗作用素は Galerkin ブロックとして V サイクルを構成した。

${iWmgTable}

- 詳細空間のみの平滑化では収束しない。全空間平滑化なら収束するが幾何 MG より遅い。
- 前処理として CG に組み込むと有効 (対角は各レベルで厳密):

${iwpcgTable}

  CG は N とともに増え (N=256 では 100 回で未収束)、WMG-PCG は 11→23 とゆっくりしか増えない。

## J. Wavelet Integral Skipping (重み付き積分)

I = ∫ f·w (w はピクセルフィルタ) を Haar 係数で I = Σ c_λ d_λ と展開し、フィルタのレベル別寄与と切り詰め誤差を測った (128², 6 レベル)。

${jFilterTable}

- box (8×8 ピクセル): レベル 0–2 (サポート ≤ 8) の寄与は厳密にゼロ。この 3 レベルを捨てても相対誤差 0 (恒等式)。残るのはレベル 3 以上と近似ブロック。
- Gaussian (σ=1/32): 細かいレベル 0–1 を捨てて相対誤差 ${sci(J.filters[1].truncation[2].relError)}、0–2 で ${sci(J.filters[1].truncation[3].relError)}。
- 128 格子のウェーブレット和と dense 512² の厳密積分の差は box で ${sci(J.filters[0].denseVsWavelet)}、Gaussian で ${sci(J.filters[1].denseVsWavelet)} で、格子上の離散化によるもの。

同じピクセル積分を N=${J.samples} サンプルで推定 (${J.seeds} シード):

${jTable}

**読み取り**:
- 詳細を捨てたブロック平均は plain MC より ${Math.round(jEst.plain.variance / jEst.blockMean.variance)} 倍低分散。係数ビューが「どの計算を省略できるか」を説明する。
- さらに大きいのはサンプル分布の効果で、重みに沿った重点サンプリングは plain の ${Math.round(jEst.plain.variance / jEst.importance.variance)} 倍。ブロック平均が無駄にするサンプル (ピクセル外) を使わないため。
- つまりウェーブレットの消滅性は正しさ (厳密な省略) を与えるが、分散の大半は「どこにサンプルを置くか」で決まる。

### SNR ベースの適応しきい値

レベル群の寄与 E_lev とその標準誤差をサンプルから推定し、|E_lev| ≥ z·SE のレベルだけ残した (N=${JSNR.samples}, ${JSNR.seeds} シード, サンプリングレベル ${JSNR.sampleLevel})。

${jSnrTable}

**読み取り**:
- box: z≤3 では全レベルが残り (コスト 6.0)、誤差は z=0 と同等。z を上げると保持 ${f2(jSnrRow(BOX, 8).keptLevels)} まで減るが RMSE は ${sci(Math.sqrt(jSnrRow(BOX, 0).mse))} から ${sci(Math.sqrt(jSnrRow(BOX, 8).mse))} に悪化する。
- Gaussian: z=3 で RMSE が ${sci(Math.sqrt(jSnrRow(GAUSS, 0).mse))} から ${sci(Math.sqrt(jSnrRow(GAUSS, 3).mse))} にわずかに改善するが、z=6–8 では悪化する。改善は偶然 (負の寄与レベルが落ちた) で、SNR 規則自体が系統的に良い選択をしているわけではない。
- モデル分散は詳細レベルが支配する (varDetails/varApprox ≈ ${Math.round(jTruth(BOX).varDetails / jTruth(BOX).varApprox)} (box), ${Math.round(jTruth(GAUSS).varDetails / jTruth(GAUSS).varApprox)} (Gaussian)) が、剪定しても経験分散は減らない。最大のレベル群は決して落とされず、保持集合の揺らぎが新たな分散を生むため。
- 結論: SNR ベースのレベル剪定は、この設定では「誤差 vs 計算量」を改善しない。分散削減は係数の剪定ではなくサンプル分布 (重点サンプリング) から得られた (上の節)。

## K. Wavelet Visibility (可視性マスク)

128² の平面に 3 つの円盤オクルーダを置き、遮蔽領域のシェーディングを多重解像度マスクで省略した。マスクは可視性関数 V の Haar 有意構造 (ブロックが完全遮蔽なら、より細かい全スケールで V の係数が消える) として構成する。

${kTable}

可視性の非零ウェーブレット係数 (細→粗): ${K.levelNonzero.join(", ")}。

**読み取り**:
- 保守的幾何テスト (円盤と矩形の厳密判定) は V テストを ${kRow("brute force").visibilityTests} から ${kRow("hierarchical conservative").visibilityTests} に減らし (約 ${Math.round(kRow("brute force").visibilityTests / kRow("hierarchical conservative").visibilityTests)} 分の 1)、シェーディングを ${(100 * kRow("hierarchical conservative").skippedFraction).toFixed(1)}% 省略し、誤差は厳密に 0。
- 中心 1 点サンプリングは ${(100 * kRow("hierarchical center-sample").skippedFraction).toFixed(1)}% 省略するが相対誤差 ${sci(kRow("hierarchical center-sample").relError)}。非保守的なマスクは可視画素を捨てる。
- 5 点サンプリングはこの場面では偶然 0 誤差だが保証はなく、V テストも削減できない (${kRow("hierarchical 5-point sample").visibilityTests} > ${kRow("brute force").visibilityTests})。サンプリングでは「完全可視」を早期に判定できないため。
- 非零係数は細かくなるほど約 2 倍ずつ増える。マスクのコストは面積ではなく境界長 (1 次元曲線) に比例する。

### ソフトシャドウ (面光源)

面光源による連続的な可視率 V(p) に対し、円と円の交差面積から厳密な保守的上界をブロックごとに計算し、上界 ≤ τ の領域だけシェーディングを省略した。

${ksTable}

**読み取り**:
- τ=0 では省略は本影の ${(100 * ksRow(0).skippedFraction).toFixed(1)}% のみで、誤差は厳密に 0。
- τ を上げると省略率が ${(100 * ksRow(0.1).skippedFraction).toFixed(1)}% まで増えるが、相対誤差は ${sci(ksRow(0.1).relError)} に保たれる (上界による保証)。
- 面光源が大きく半影が広い設定なので、省略できるのは主に本影で、τ による追加の節約は数 % にとどまる。
- 注意: 当初は光源サンプル数から被覆率の下界を作る実装にしたが、サンプル比率は真の被覆率の下界にならず τ=0 でも誤差が出た。円交差面積の厳密式に置き換えて初めて保守的になった。

### 3D オクルーダ (複数球)

奥行きの違う 3 球による影を考える。各球の光源平面への射影は円盤なので単一球の厳密被覆率が使え、和集合は少なくとも最大値だけ覆うので V ≤ 1 − max_i O_i が成り立つ。

${ks3Table}

**読み取り**:
- τ=0 では本影のみを省略し誤差は厳密に 0。上界が保守的であることを確認。
- τ=0.1 で省略 ${(100 * ks3Row(0.1).skippedFraction).toFixed(1)}%、相対誤差 ${sci(ks3Row(0.1).relError)}。
- 球が小さいため省略率は限定的だが、この上界の構成は任意個の 3D オクルーダに一般化できる。
- 参照 V は 256 光源サンプルによる推定 (和集合面積に閉形式がないため)。
- 2 球で包除原理によるタイトな上界 (A1 + A2 − min(A12, A1max, A2max)) も試したが、省略率は最大値上界と同一だった。省略を決める領域では 2 つの影円盤が強く重なっており A12 が min(A1, A2) 程度になるため。

### 可視性の時間変化 (動くオクルーダ)

${ktTable}

- 全体走査は早期終了のおかげで 1 フレーム約 740 テストで済む。
- 前フレームのリーフを再検査する増分更新は、むしろ高コスト (870 → 1668 テスト)。変更ブロックが画素まで細分化され、そのリーフが毎フレーム蓄積して再検査されるため。
- 含意: マスクの時間的コヒーレンスはそのままでは計算削減にならない。既知の動きでマスクを予測し、境界帯だけ再検査する方式が必要。

ただし境界帯のみの再検査にも下限がある: 正しいアルゴリズムは境界に接するブロックとその祖先を必ず調べる。その最小ノード集合を測ると:

${ktbTable}

- 全体走査は最小ノード集合の約 ${f2(KTB.rows[0].overhead)} 倍のテストで済んでおり、単純な予測シフトで削れる訪問数は限られる。

余裕 (margin) を保存して動き δ 以内のリーフだけ再検査する方式を実装した:

${ktmTable}

- 幾何評価 (hypot を含む分類) は最終フレームで ${KTM.rows[KTM.rows.length - 1].geometry} 回まで減る (全体走査は ${KTM.rows[KTM.rows.length - 1].fullTests} 回、約 4.7 分の 1)。
- 一方で訪問ノード数は増える (${KTM.rows[KTM.rows.length - 1].visits})。境界付近のリーフが細分化されて蓄積するため。
- したがって幾何評価が支配的なコストモデルでは有効だが、訪問数で測ると得ではない。

周期的なマスク再構築を入れると:

${ktm2Table}

- 再構築間隔 2 で訪問は ${f2(ktm2Row(2).meanVisits)} まで減る (なし: ${f2(ktm2Row(Infinity).meanVisits)}) が、幾何は ${f2(ktm2Row(2).meanGeometry)} に増える (なし: ${f2(ktm2Row(Infinity).meanGeometry)})。再構築フレームが全体走査を払うため。
- 単純合計では間隔 2 が最小 (${Math.round(ktm2Row(2).meanVisits + ktm2Row(2).meanGeometry)} vs ${Math.round(ktm2Row(Infinity).meanVisits + ktm2Row(Infinity).meanGeometry)})。ただし幾何を訪問の 10 倍と重み付けると逆転する。どちらが得かは相対コスト次第。

## L. Wavelet Transport (移流の適応時間発展)

周期トーラス上の移流方程式 ∂u/∂t + v·∇u = 0 (v = (0.1, 0.05)) を半ラグランジュ + 双三次補間で T=1 まで ${L.steps} ステップ解いた。各ステップ後に大きい M 個の詳細係数だけ残す「ウェーブレット適応」と、最後にだけ圧縮する post-hoc、全係数の full を比較する。

${lTable}

**読み取り**:
- 全係数でも誤差は ${sci(lRow("haar", 1).adaptiveError)} で、移流スキーム自体の拡散が支配的。
- 5% (${lRow("haar", 0.05).keptCoefficients}/${L.N * L.N} 係数) では post-hoc 圧縮の誤差は ${sci(lRow("haar", 0.05).posthocError)} (Haar) で full とほぼ同じ。最終フレームは非常に圧縮しやすい。
- しかしステップごとに剪定すると ${sci(lRow("haar", 0.05).adaptiveError)} (Haar) / ${sci(lRow("d4", 0.05).adaptiveError)} (D4) まで悪化する。剪定誤差が時間発展で蓄積する。
- D4 の方が時間発展中の剪定に強い (5%: ${sci(lRow("d4", 0.05).adaptiveError)} vs ${sci(lRow("haar", 0.05).adaptiveError)}、10%: ${sci(lRow("d4", 0.1).adaptiveError)} vs ${sci(lRow("haar", 0.1).adaptiveError)})。
- 1% では適応は full の約 ${f2(lRow("haar", 0.01).adaptiveError / lRow("haar", 1).adaptiveError)} 倍 (Haar)。
- 含意: 「フレームの圧縮性」と「時間発展中の剪定誤差の蓄積」は別の量として評価する必要がある。

### レート歪み配分 (時間方向)

均等配分 (各フレーム B/T 係数) と、全フレームの二乗係数を大きい順に B 個配る RD 配分を比較した。

${rdTable}

**読み取り**:
- 均質なパン列では gain ≈ ${f3(rdRow("pan", 8192).gain)}。フレーム統計が同じなので均等配分がすでに最適。
- 異種内容 (前半 scene、後半 checker) では gain が ${f3(rdRow("mixed", 8192).gain)} (B=8192) まで増える。RD は難しいフレームに約 4–5 倍の係数を割り当てる (例: B=8192 で ${Math.min(...rdRow("mixed", 8192).counts)} vs ${Math.max(...rdRow("mixed", 8192).counts)})。
- 注意: 指標は RD の目的関数と同じ全体相対二乗誤差。フレームごとの相対誤差で評価すると RD は逆に悪く見える (難しいフレームに集中するため) ことも確認した。
- 含意: レート歪み配分はフレーム間で複雑さが違うときに効く。時間方向の適応は「均質かどうか」で決めるべき。

### 係数レベルの適応更新 (歪み目標の RD 停止規則)

各ステップ後に「捨てる係数のエネルギーが ε·E0 以下」になるまで係数を残す規則を試し、その総レートを固定 M 方式に渡して比較した。

${ardTable}

**読み取り**:
- gain は ${f2(Math.min(...ARD.map((r) => r.gain)))}–${f2(Math.max(...ARD.map((r) => r.gain)))} で、適応規則は固定 M に勝てない。
- 理由: この規則は序盤に係数を多く配り (367 → 25 → 3 → 2 …)、終盤を粗くする。最終誤差は終盤の精度に強く依存するため、均等配分の方が良い。
- 自己強化的な崩壊: 現在フレームのエネルギーを目標にすると、剪定済みフレームから次の目標を作るため表現が急速に潰れる (誤差 0.385)。初期フレームのエネルギーを固定目標にすると崩壊は防げるが、利得は出ない。

### 誤差フィードバック付き RD 配分

総歪み予算 Dtot = ε·E0 を残りステップ数で割った許容量を各ステップの目標にし、実際に捨てたエネルギーを累積してフィードバックした。

${ardFBTable}

**読み取り**:
- gain は ${f2(Math.min(...ARDFB.map((r) => r.gain)))}–${f2(Math.max(...ARDFB.map((r) => r.gain)))}。均質な列では配分の改善余地がなく、レートが大きいほど 1 に近づく。
- 前の規則 (一定目標) より崩壊しないが、固定 M を超えない。誤差フィードバックは「崩壊」は防ぐが「利得」は生まない。
- 一貫した結論: 均質な移流列では、どの時間方向配分規則も均等配分に勝てない (RD フレーム配分の gain 1.00 と同じ)。

### スキーム比較 (半ラグランジュ vs 上流差分)

同じコスト (1 ステップ 1 回の場の評価) で 50 ステップの移流を比較した。剪定は毎ステップ同じ係数割合で行う。

${lsTable}

- 剪定なしでは半ラグランジュ (${sci(LS.rows[0].error)}) が上流差分 (${sci(LS.rows.find((r) => r.scheme === "upwind" && r.fraction === 1).error)}) より正確。
- 5% まで剪定すると、上流差分の劣化比は ${f2(LS.rows.find((r) => r.scheme === "upwind" && r.fraction === 0.05).ratio)} で半ラグランジュ (${f2(LS.rows.find((r) => r.scheme === "semi-Lagrangian" && r.fraction === 0.05).ratio)}) より小さい。拡散的で滑らかな解を持つスキームほど剪定に強い。
- 25% では両者とも劣化比 ${f2(LS.rows.find((r) => r.scheme === "upwind" && r.fraction === 0.25).ratio)} で同じ。絶対誤差では半ラグランジュが依然良い。
- 含意: 剪定に強いのは「もともと滑らかな」スキームだが、絶対精度とのトレードオフがある。

### 局所的な場 (ブロブ)

同じ係数割合で剪定したときの誤差:

${locTable}

- ブロブ場の誤差下限 (剪定なし) は ${sci(LOC.rows[LOC.rows.length - 1].error)} で scene の ${sci(L.rows.find((q) => q.bank === "haar" && q.fraction === 1).adaptiveError)} より 1 桁低い。
- しかし低レート (1–2%) では scene より悪く、25% 以上で大きく勝つ。局所化は「剪定に強い」ことを意味しない: 少ない係数に集中した特徴を落とすと相対的に大きな損失になり、レートが十分高いときに初めて強みが出る。

## M. Wavelet × Temporal Coherence

8 フレームのパン映像で、有意係数集合 S_t (上位 M 個) の時間安定性と、集合を再利用したときの誤差を測った。同じ M で independent (毎フレーム M 項近似)、mask (S_{t−1} の値を再利用し、新規有意係数だけ再計算)、residual (実験 H の残差方式) を比較する。

${mTable}

**読み取り**:
- 支持集合の重なり (Jaccard) は遅い動きで ${f3(mRow(0.005, "haar", 0.02).jaccard)}–${f3(mRow(0.005, "haar", 0.25).jaccard)}、速い動きで ${f3(mRow(0.02, "haar", 0.02).jaccard)}–${f3(mRow(0.02, "haar", 0.25).jaccard)} (Haar)。新規係数率 = 実際に再計算が必要な割合は遅い動きで ${f3(mRow(0.005, "haar", 0.25).newFraction)}–${f3(mRow(0.005, "haar", 0.02).newFraction)}、速い動きで ${f3(mRow(0.02, "haar", 0.25).newFraction)}–${f3(mRow(0.02, "haar", 0.02).newFraction)}。
- しかしマスク再利用は独立レンダリングより大幅に悪い (5%, 遅い動き: ${sci(mRow(0.005, "haar", 0.05).mask)} vs ${sci(mRow(0.005, "haar", 0.05).independent)})。支持が安定でも係数の値はドリフトし、古い値を保持すると誤差が蓄積する。
- 残差再利用は遅い動きで独立より良い (5%: ${sci(mRow(0.005, "haar", 0.05).residual)} vs ${sci(mRow(0.005, "haar", 0.05).independent)}) が、速い動きの小予算では負ける (2%: ${sci(mRow(0.02, "haar", 0.02).residual)} vs ${sci(mRow(0.02, "haar", 0.02).independent)})。
- 結論: 時間的コヒーレンスは「どの係数を残すか (支持)」ではなく「値をどう更新するか (残差)」として使うべき。支持集合の安定性は値の安定性を意味しない。

### 周期的リフレッシュを入れると差は縮まるか

マスク再利用で k フレームごとに保持値を再計算した (k=1 は毎フレーム全再計算 = 独立レンダリング)。

${mRefreshTable}

- リフレッシュはマスク再利用を単調に改善する (k=2 で再計算は約半分、遅い動き 5%: 0.125 → 0.072)。
- しかし上限は k=1 (独立レンダリング) で、それでも残差再利用 (遅い動き 5%: 0.016) には届かない。**差は閉じない**。
- 理由: マスク再利用は「支持が同じでも値が変わる」誤差を保持し続ける。リフレッシュはそれを減らすだけで、値そのものを残差で更新する方式には構造的に勝てない。

## N. Wavelet × Low Rank

各ウェーブレット部分帯域の係数行列を SVD で低ランク近似し、同じ係数予算 K で M 項近似と比較した (近似部分帯域は両者とも全保持、低ランクのコストは r(2n+1))。

${nTable}

**読み取り**:
- scene では M 項近似が全予算で勝つ (Haar, K=2048: ${sci(nRow("scene", "haar", 2048).mTerm)} vs ${sci(nRow("scene", "haar", 2048).lowRank)})。エッジ・テクスチャの部分帯域は特異値が減衰せず、低ランク構造がない。
- smooth では K が大きいとき低ランクが勝つ (Haar, K=1024: ${sci(nRow("smooth", "haar", 1024).lowRank)} vs ${sci(nRow("smooth", "haar", 1024).mTerm)}、K=2048: ${sci(nRow("smooth", "haar", 2048).lowRank)} vs ${sci(nRow("smooth", "haar", 2048).mTerm)})。滑らかな部分帯域は特異値が急減衰し、r(2n+1) のコストで帯域全体を表現できるため。
- 小予算では低ランクは不利 (1 ランクのコスト 2n+1 が大きい)。
- ハイブリッド (各サブバンドをスパースか低ランクに割り当て、限界利得/コストで配分) は、scene では M 項近似と完全に一致し回帰しない (K=2048: ${sci(nRow("scene", "haar", 2048).hybrid)})。smooth では K≥1024 で両方の純粋手法を上回る (Haar K=2048: ${sci(nRow("smooth", "haar", 2048).hybrid)} vs ${sci(nRow("smooth", "haar", 2048).mTerm)} / ${sci(nRow("smooth", "haar", 2048).lowRank)}; D4 K=2048: ${sci(nRow("smooth", "d4", 2048).hybrid)} vs ${sci(nRow("smooth", "d4", 2048).mTerm)} / ${sci(nRow("smooth", "d4", 2048).lowRank)})。
- ブロック低ランク (8×8 ブロックごとの SVD、1 ランクのコスト 2b+1) は全帯域低ランクより中間予算で良い (smooth Haar K=1024: ${sci(nRow("smooth", "haar", 1024).blockLowRank)} で全手法中 best) が、高予算では全帯域低ランク/ハイブリッドに負ける (K=2048: ${sci(nRow("smooth", "haar", 2048).blockLowRank)} vs ${sci(nRow("smooth", "haar", 2048).lowRank)} / ${sci(nRow("smooth", "haar", 2048).hybrid)})。scene では M 項に負け続ける。
- 残差ハイブリッド (M 項の後に残差へブロック低ランク) は既存ハイブリッドに勝てない (smooth Haar K=2048: ${sci(nRow("smooth", "haar", 2048).residualHybrid)} vs ${sci(nRow("smooth", "haar", 2048).hybrid)})。残差は低ランク構造を失うため。
- 小予算ではハイブリッドは M 項と一致する (低ランクに回す余裕がない)。低ランクは「滑らかで相関の強い部分帯域 × 高予算」で有効で、スパース性と相補的である。

## O. Wavelet × Monte Carlo: 係数ごとの重点サンプリング

各係数を q_λ ∝ |ψ_λ| で推定し、分散最適配分 n_λ ∝ σ_λ でサンプルを配分した (128², Haar, ||ψ_λ||₁ = s)。同じ総予算で適応クアッドツリーと比較する。

${oTable}

**読み取り**:
- 係数ごとの IS は適応法に大きく負ける (scene, N=65536: ${sci(oRow("scene", 65536).isThreshold)} vs ${sci(oRow("scene", 65536).adaptive)})。16k 個の係数すべてに触る必要があり、各係数の推定雑音が大きい。
- 有意係数だけに配分しても (is-threshold)、真の上位集合を使っても (is-oracle: ${sci(oRow("scene", 65536).isOracle)})、改善は限定的。2 サンプルのパイロットでは選択自体が雑で、オラクル支持でも値の推定雑音が支配する。
- 分散最適配分 n_λ ∝ σ_λ は意図どおり働いているが、推定器クラス (係数ごとに独立推定) がボトルネックである。適応分割は「必要ない係数を推定しない」ことで勝っている。
- 含意: ウェーブレット × MC で効くのは係数空間の重点サンプリングよりも階層的な分割・再利用 (実験 B) であり、重点サンプリングは係数ではなく積分のサンプル分布に対して使うべき (実験 J)。

## P. Wavelet GPU Kernel

2D Haar 変換を CPU (Node, Float64) と GPU (CUDA, Float32) で測った。GPU は RTX 4070 Ti (sm_89, 60 SMs)。CUDA 側は (i) ナイーブな行・列 2 パス、(ii) 2×2 の入出力を 1 スレッドで処理する融合 1 パス、(iii) 融合カーネルを各レベルに適用するマルチレベル (gpu/haar_gpu.cu)。

${pTable}

**読み取り**:
- 融合カーネルは 2 パス版より ${f2(minNF)}–${f2(maxNF)} 倍速い。メモリトラフィックが半分になり、行パスの stride-2 アクセスも消えるため。
- float4 入出力の完全ベクトル化 (vec4io) も融合カーネルと同等 (N=4096: ${f4(gpu(4096, "vec4io"))} vs ${f4(gpu(4096, "fused"))} ms)。N=512 ではむしろわずかに遅い。帯域律速のカーネルでは 128-bit アクセスの効果は出ない。
- 共有メモリ・タイル化カーネル (行変換 → 列変換を共有メモリ内で実行) も融合カーネルと同等 (N=4096 で ${f4(gpu(4096, "shared"))} vs ${f4(gpu(4096, "fused"))} ms)。融合カーネルが既にグローバルトラフィックを最小 (読み書き各 1 回) にしているため、中間結果の往復を省いても帯域は変わらない。
- D4 (4×4 のハローを 1 スレッドで集める非分離カーネル) は Haar 融合の ${f2(gpu(2048, "d4") / gpu(2048, "fused"))} 倍 (N=2048)。N=4096 では帯域律速で差がない (${f4(gpu(4096, "d4"))} vs ${f4(gpu(4096, "fused"))} ms)。ハローのコストは帯域に余裕があるときだけ見える。
- D4 のマルチレベル ping-pong も Haar と同等の時間 (N=4096 で ${f4(gpu(4096, "multippd4"))} vs ${f4(gpu(4096, "multipp"))} ms)。帯域律速なのでステンシル幅はコストにならず、近似精度は D4 が上 (実験 A)。D4 マルチレベルの host 参照との差は float32 の蓄積 (${sci(2.44e-4)} at N=4096)。
- N=4096 (入出力 128 MB で L2 48 MB に収まらない) では融合 ${f4(gpu(4096, "fused"))} ms、実効 ${Math.round(gpu(4096, "gb"))} GB/s で理論 504 GB/s の約 ${Math.round((100 * gpu(4096, "gb")) / 504)}%。
- N≤2048 はデータが L2 に収まるため実効帯域が HBM 理論値を超えて表示される (キャッシュ内)。GB/s は参考値。
- マルチレベルは各レベルのブロックコピーが支配的だったので、LL を 2 バッファで ping-pong し詳細を最終配列へ直接書く版を実装: ${f4(gpu(4096, "multipp"))} ms で、コピー版 ${f4(gpu(4096, "multi"))} の約 ${f2(gpu(4096, "multi") / gpu(4096, "multipp"))} 分の 1。CPU マルチレベル ${f3(pRow(4096, "haar", "multilevel").ms)} ms の約 ${Math.round(pRow(4096, "haar", "multilevel").ms / gpu(4096, "multipp"))} 倍速い。split カーネルの float4 化は ${f4(gpu(4096, "multippv"))} ms でほぼ変わらない (帯域律速)。
- 正しさ: 融合・マルチレベルとも host 参照と完全一致 (maxErr = 0)。
- 注意: CPU は最適化前の JS で GC 変動があり、GPU も実行ごとの変動が大きい。倍率は桁の目安。
- 次の一手: 帯域律速なので、float4 のベクトル化ロードと共有メモリでのタイル化でさらに改善できる。
- 単一カーネル融合の試み: 64×64 タイル内の全レベルを共有メモリで処理するカーネルを実装したが、タイルより粗いレベル (16×16 以下) の引き継ぎに未解決の不一致が残った。検証済みでないため撤回し、数値は残さない。

## Q. Wavelet Integral Skipping: 時間重み付き積分

アニメーション列 (64×64×16) に対する I = ∫∫ f·w (w = 8×8 ピクセル × 8 フレームのシャッター) を 3D Haar 係数で展開した。非零の重み係数は ${Q.total - Q.zeroD}/${Q.total} (${f2((100 * (Q.total - Q.zeroD)) / Q.total)}%) だけである。

${qTable}

**読み取り**:
- 重み付き剪定は M=1024 (非零寄与の総数) で誤差 0。M=16 でも ${sci(qRow(16).weighted)} で、大きさによる M 項近似の ${sci(qRow(16).plain)} より ${Math.round(qRow(16).plain / qRow(16).weighted)} 倍良い。
- 格子離散化の差 (64²×16 格子 vs 時間 128 点・空間 128² の求積) は ${sci(Q.gridVsExact)}。
- 誤差曲線は符号付き和のため単調ではない。M を増やすと負の寄与が入り一時的に悪化することがある。
- 含意: 「大きい係数」ではなく「積分に寄与する係数」で剪定すべき。時間方向の重みでも同じ原理が働き、シャッターとピクセルフィルタはウェーブレット基底で非常にスパースになる。

### 重点サンプリングとの比較 (同じサンプル数)

${qEstTable}

**読み取り**:
- w に沿った重点サンプリングは RMSE ${sci(Math.sqrt(Q.estimators.rows[0].importance.mse))} (4096) → ${sci(Math.sqrt(Q.estimators.rows[1].importance.mse))} (16384) で、真値 ${f4(Q.estimators.rows[0].exact)} に対してほぼ厳密。分散はサンプル数に比例して減る。
- 一様粒子のヒストグラムから係数を推定して寄与で剪定する方式は、どの M でも RMSE 約 ${f2(Math.max(...Q.estimators.rows[0].pruned.map((p) => Math.sqrt(p.mse))))} で使い物にならない。粒子が ψ の支持に入らず、係数推定が雑音に支配されるため。
- oracle (厳密係数で同じ M 項剪定) は M=1024 で誤差 0、M=16 で ${sci(Q.estimators.rows[0].pruned.find((p) => p.M === 16).oracle)}。剪定自体は係数が厳密なら有効。
- 結論: 重み付き積分では「どの係数を残すか」より「どこからサンプルするか」が支配的。剪定は圧縮には有効だが、係数推定を伴う推定器としては重点サンプリングに勝てない。

## R. Wavelet × Multigrid (3D ポアソン)

32³ の周期ポアソン方程式 (7 点差分、32768 未知数) で実験 I と同じ比較をした。

${rTable}

**読み取り**:
- 3D でも MG は ${rRow("mg-bilinear").iterations} V サイクルで収束し、MGPCG は ${rRow("mgpcg").iterations} 反復。次元が上がってもマルチグリッドの反復数はほぼ変わらない (2D: 12 / 7)。
- Haar 転送 MG は ${rRow("mg-haar").iterations} で双一次 (${rRow("mg-bilinear").iterations}) より悪い (2D と同じ傾向)。
- ウェーブレット対角前処理は ${rRow("pcg-haar").iterations} / ${rRow("pcg-d4").iterations} 反復で、素の CG (${rRow("cg").iterations}) より悪い。この右辺は数個の固有モードの和で素の CG が異常に速いためで、「前処理は常に得とは限らない」という古典的な注意点を確認したもの。
- Jacobi は 500 回で残差 ${sci(rRow("jacobi").finalResidual)}。

x のみ粗化の対照実験:

${rvcxTable}

- MG では強方向を粗化するときだけ収束する (強 x 11 サイクル、強 y,z 60 で未収束)。強 y,z は y,z 粗化で 12 サイクル。強 x は CG が 200 未収束でも WMG 前処理で 8 反復に短縮する。

### 3D 変係数 (滑らかな a)

${rvcTable}

- 滑らかな係数場では点スムーザは 60 サイクルでも 1e-8 に届かないが、x 線スムーザは ${rvcRow("smooth a (isotropic)", "line-x").iterations} サイクルで収束する。
- 強 x 異方性では線スムーザでも未収束だが残差は ${sci(rvcRow("smooth a, strong x", "line-x").finalResidual)} で、点 (${sci(rvcRow("smooth a, strong x", "point").finalResidual)}) より約 7 倍良い。

### 異方性 3D と x 線スムーザ

対角異方性 A = diag(ax, ay, az) の 3D ポアソンで、点スムーザと x 線スムーザ (行ごとに x 方向の周期三重対角系を厳密に解く) を同じ V サイクルで比較した。

${rLineTable}

**読み取り**:
- 等方では線スムーザが 17 → ${rlRow("isotropic", "line-x").iterations} (x のみ)、${rlRow("isotropic", "line-alternate").iterations} (交互) に改善。
- x が強い異方性 (1:1e-3:1e-3) では点スムーザは未収束、線スムーザは ${rlRow("strong x (1:1e-3:1e-3)", "line-x").iterations} 回で収束する。
- y,z が強い異方性 (1e-3:1:1) ではどの線スムーザも 60 サイクルでは未収束 (交互で残差 ${sci(rlRow("strong y,z (1e-3:1:1)", "line-alternate").finalResidual)})。点スムーザ (${sci(rlRow("strong y,z (1e-3:1:1)", "point").finalResidual)}) より 4 桁良いが、tolerance には届かない。弱い方向 (x) の誤差は線緩和では平滑化できず、等方的な粗格子でも解消しないため。次の一手はセミコアーセニング (強い方向だけ粗くする)。

### セミコアーセニング (強い方向だけ粗く)

y,z だけを粗くし x を全解像度のまま残す V サイクルを実装した。

${rSemiTable}

**読み取り**:
- 再離散化 + 4 倍スケーリング: y,z 強異方性は ${rSemiRow("strong y,z (1e-3:1:1)").iterations} サイクルで収束する (線スムーザだけでは届かなかった壁を粗空間の側から突破) が、等方は発散する (残差 ${sci(rSemiRow("isotropic").finalResidual)})。粗くしない x 方向にも 4 倍補正が効くため。
- Galerkin 粗作用素 (A_c = R A P) にすると両方が収束する (y,z: ${rGalRow("strong y,z (1e-3:1:1)").iterations}、等方: ${rGalRow("isotropic").iterations})。x 方向のスケーリングが正しくなった。
- ただし Galerkin は反復数が増える (y,z: ${rSemiRow("strong y,z (1e-3:1:1)").iterations} → ${rGalRow("strong y,z (1e-3:1:1)").iterations}、等方は標準 MG の 17 より遅い)。安定性と速度のトレードオフがあり、ケースに応じた使い分けが必要。

### 粗作用素の実対角を使った線スムーザ (N=16)

${rExactTable}

**読み取り**:
- y,z 強異方性: 点スムーザは ${rExactRow("strong y,z (1e-3:1:1)", "point").iterations} で収束するが、y/z 線スムーザは ${rExactRow("strong y,z (1e-3:1:1)", "line-yz").iterations} でも未収束。等方では点 ${rExactRow("isotropic", "point").iterations} → 線 ${rExactRow("isotropic", "line-yz").iterations} と線が勝つ。
- 点スムーザの対角を厳密にすると y,z はさらに改善する (表の点の列)。線スムーザは対角だけでは改善しないが、行ブロック全体 (三重対角の非対角も) を Galerkin 作用素に一致させた x 線 GS は y,z を ${rExactRow("strong y,z (1e-3:1:1)", "point").iterations} → ${rExactRow("strong y,z (1e-3:1:1)", "line-x-row").iterations} に改善して収束する。原因は対角だけでなく非対角成分の不一致だった。
- このケースの最良は依然「再離散化セミコアーセニング + 点スムーザ」(N=32 で 12 サイクル)。
- y のみを粗くする (Galerkin, 点) と両ケースとも発散する (残差 NaN)。強い方向を 1 つだけ粗くしても不足で、強結合方向はすべて粗くする必要がある。
- Galerkin サイクル内の線スムーザは等方を改善する (点 ${rGalRow("isotropic").iterations} → x 線 ${rGalRow("isotropic", "line-x").iterations} → y/z 線 ${rGalRow("isotropic", "line-yz").iterations}) が、y,z 強異方性は悪化する (点 ${rGalRow("strong y,z (1e-3:1:1)").iterations} → ${rGalRow("strong y,z (1e-3:1:1)", "line-yz").iterations} で未収束)。粗いレベルの作用素は Galerkin で、線スムーザの行系は再離散化近似なので、両者の食い違いが強異方性で効くため。再離散化サイクルの点スムーザ (12) が依然このケースの最良である。

## S. Wavelet × Temporal Coherence: 時空間 3D 変換

8 フレームのパン映像 (128²) を 3D (x, y, t) Haar 変換し、同じ総係数予算 K でフレームごとの 2D 符号化と比較した。

${sTable}

**読み取り**:
- 遅い動きでは 3D が全予算で勝つ (gain ${f2(sRow(0.005, 64).gain)}–${f2(sRow(0.005, 4096).gain)})。時間方向のコヒーレンスを変換が利用できている。
- 速い動きでは小予算では勝つ (${f2(sRow(0.02, 64).gain)}) が、K=4096 では負ける (gain ${f2(sRow(0.02, 4096).gain)})。時間方向の詳細係数が増え、フレーム独立のほうが効率的になる。
- 含意: 時間的コヒーレンスの恩恵は「動きが小さく係数予算が小さい」領域に集中する。動きが大きい場合は動き補償付きの時空間変換が必要。

### 動き補償 (せん断) を入れた場合

${sShearTable}

**読み取り**:
- 既知の動きでせん断すると 3D 変換の利得は大幅に上がる: K=4096 で遅い動き ${f2(sRow(0.005, 4096, 0).gain)} → ${f2(sRow(0.005, 4096, 1).gain)}、速い動き ${f2(sRow(0.02, 4096, 0).gain)} → ${f2(sRow(0.02, 4096, 1).gain)}。
- せん断 1 (完全補償) では列が静的になり、3D 変換は 1 フレーム分の係数でほぼ厳密に表現できる (誤差 ${sci(sRow(0.005, 4096, 1).spatioTemporal)})。
- せん断 0.5 でも利得は ${f2(sRow(0.005, 4096, 0.5).gain)}–${f2(sRow(0.02, 256, 0.5).gain)} に改善する。
- 含意: 時間方向のウェーブレットは動き補償と組み合わせて初めて本領を発揮する (実験 F のせん断整列と同じ構図)。

### 時間方向の実効ランク

空間サブバンドごとに (空間×時間) 係数行列の特異値を測った (8 フレーム)。

${strTable}

- エネルギー重み付き実効ランクは ${f2(strRow(0.005).meanRank)} (遅い) / ${f2(strRow(0.02).meanRank)} (速い) で大きく変わらない。時間方向は 2〜3 モードでほぼ表せるが、最大ランクは ${strRow(0.005).maxRank} (尾は全モードに乗る)。
- 速度の影響はランクより尾のエネルギー配分に出る (最大特異値の割合が ${f3(strRow(0.005).meanTop1)} → ${f3(strRow(0.02).meanTop1)})。
- 含意: 時間方向の低ランク近似は動きの大きさに鈍感で、平均的な場面で 2〜3 モード残せば十分。細部の必要量だけが速度とともに増える。

### 時間低ランク符号化

各サブバンドの時間上位モードへ射影し、モード画像を係数として数える (1 モードのコスト = そのサブバンドの空間サイズ)。同じ総予算でフレーム独立 2D 符号化と比較する。

${slrTable}

- 極小予算ではわずかに勝つ (B=64 で gain ${f2(SLR[0].rows[0].gain)}) が、予算が増えると大きく負ける (B=4096 で ${f2(SLR[0].rows[3].gain)})。
- 理由: 1 モードのコストが空間サイズ n_s に比例し、最細サブバンドでは 1 モード = 4096 係数。同じコストで M 項近似は 4096 個のスパース係数を取れる。
- 含意: 時間方向の低ランク性 (実効 2〜3 モード) は存在するが、コスト構造のためスパース性に勝てない。実験 N の低ランク vs スパースと同じ結論である。

## T. 2D セミコアーセニングの cross-repo 検証

provable-skips の実験 20 (周期 64²、A = −(1/h²)(δxx + 4δyy)、Galerkin、ν=1+1、最粗は厳密解) をこちらの実装で再現した。彼らの check.py を実行して報告値そのものも確認済み。

${tTable}

**読み取り**:
- 標準点 Jacobi では全構成収束する (ρ ${f3(tRow("both", "point").rho)} / ${f3(tRow("y", "point").rho)})。
- 彼らの記号点スムーザを実装すると ρ = ${f3(tRow("both", "symbol-point").rho)} (全粗) / ${f3(tRow("y", "symbol-point").rho)} (半粗 y) で発散し、報告値 (1.132 / 13.18) を定性的に再現する。値の差は V サイクルの細部と ρ 推定法 (残差/誤差ノルム比) による。
- 記号線スムーザは ρ = ${f3(tRow("both", "symbol-line").rho)} (全粗) / ${f3(tRow("y", "symbol-line").rho)} (半粗 y) で、彼らの 0.219 / 95.03 は再現しない。転送作用素を彼らの定義に合わせても結果は不変だったので、差は転送由来ではない。
- 彼らの check.py の線スムーザだけを厳密 y 線 GS に差し替えると ρ = 2.37 になる (results/ps_variant_output.txt)。0.219 は線緩和一般の性質ではなく、彼らの記号ベース有理スムーザに固有の値である。こちらの expT では同じ厳密 y 線 GS が ρ ≈ 1.0 で、差はハーネス (最粗解・ρ 推定) に由来する。
- ハーネスを彼らに合わせ (200 サイクル、べき乗正規化、最後の 20 反復の成長率平均)、厳密 y 線 GS を再測定しても ρ = ${f3(tRow("both", "line-y").rho)} で、彼らのハーネスでの 2.37 にはならない。残る差は彼らのスペクトル法によるスムーザ適用と Galerkin 作用素の実装細部による。この cross-repo の糸はここで一旦区切り、残差を記録して次のテーマに移る。
- 最粗レベルを CG から厳密な密解法に置き換えると ρ は大きく変わる。V サイクルの ρ は最粗解の精度に非常に敏感で、これが cross-repo の残差の一因だった。
- 記号線スムーザを Fourier 領域で厳密に実装し、平均除去・厳密最粗解・200 反復平均の下で測ると ρ = ${f3(tRow("both", "symbol-line-fft").rho)} / ${f3(tRow("y", "symbol-line-fft").rho)}。報告値 (0.219 / 95.03) にはならない。転送・最粗解・スムーザ評価領域・平均除去をすべて揃えても残る差は V サイクルの実装細部にあり、ここで打ち切る。
- 注意: 我々の ρ はノルム比による推定で、厳密なスペクトル半径ではない (彼らの実験 21–24 も冪乗法の信頼性を議論している)。N=8 で一般固有値解法 (一般固有値 + QR) と比較すると:

${tExactTable}

  点スムーザは一致する (0.751) が、線 y (Gauss-Seidel) は冪乗 ${f4(teRow("both", "line-y").power)} 対 厳密 ${f4(teRow("both", "line-y").exact)} と冪乗が過大評価する。V が非対称なためで、非対称スムーザの ρ は冪乗推定で判断すべきでない。
- 結論: 「半粗格子化そのものが 2D で発散する」という未解決問題は、標準スムーザでは再現せず、記号スムーザでは発散が再現した。彼らの 0.219 は記号有理スムーザ固有の値で、線緩和一般の性質ではない。発散がスムーザ定義に由来するという説明を支持する。

## U. Wavelet × Visibility: ボリューム透過率

3 つのガウス塊からなる密度場で、視線方向 z の透過率 V(x,y) = exp(−τ) を考える。ブロック (x,y のタイル) に対し、各 z スライスでの密度の下限を積分して τ の下界を作ると V ≤ exp(−τ_min) が成り立つ。exp(−τ_min) ≤ τ の領域だけシェーディングを省略した。

${uTable}

**読み取り**:
- τ=0.1 までは省略なし。τ=0.3 で ${(100 * U.rows[2].skippedFraction).toFixed(1)}% を省略し相対誤差 ${sci(U.rows[2].relError)}、τ=0.5 で ${(100 * U.rows[3].skippedFraction).toFixed(1)}% で ${sci(U.rows[3].relError)}。
- 誤差は上界どおり τ 程度に収まる (τ=0.5、面積 25% で理論上限 0.25 に対し実測 ${f2(U.rows[3].relError)})。
- 密度の下限は空領域で 0 になるため、塊の少ない場では上界が弱く、省略できるのは本当に不透明な領域に限られる。ブロック評価数も ${U.rows[0].blockEvals} → ${U.rows[3].blockEvals} と控えめ。
- z 方向を適応分割 (密度が非零の区間だけ細分化、maxDepth 8) すると省略率は τ=0.3 で ${(100 * U.rows[2].skippedFraction).toFixed(1)}% → ${(100 * UA.rows[2].skippedFraction).toFixed(1)}%、τ=0.5 で ${(100 * U.rows[3].skippedFraction).toFixed(1)}% → ${(100 * UA.rows[3].skippedFraction).toFixed(1)}% とわずかに改善するだけだが、sigma 評価は ${(UA.rows[3].sigmaEvals / U.rows[3].sigmaEvals).toFixed(1)} 倍に増える。固定スライスで既に上界はほぼ飽和している。

## W. ウェーブレットパケットの最良基底

各ノードで「自分の係数を残す」か「4 つの子に展開する」かを、コスト Σ min(c², τ) の事後順 DP で選ぶ。τ を掃引して RD 曲線を描き、同じ保持係数数での標準多重解像度 Haar の M 項近似と比較した。

${wTable}

**読み取り**:
- smooth では最良基底が大きく勝つ (保持 2087 で gain 6.35)。周波数局在が効く滑らかな場では、適応基底が標準 dyadic 基底より優れる。
- scene では逆に標準基底が 2〜5 倍良い (gain 0.22–0.67)。エッジは dyadic 基底に向いており、パケットの自由度がむしろ悪化させる。
- 含意: 最良基底は場の種類に依存する選択で万能ではない。滑らかな場には有効、エッジ主体には標準基底が良い。

4D ライトフィールド (32x32x16x16、せん断テクスチャ) でも同じ傾向:

${w4Table}

- 低レート (τ=1e-2, 1e-3) では標準 dyadic 基底が勝ち、高レート (1e-4) では最良基底が 1.66 倍勝つ。

## X. Wavelet × LED SPD 圧縮 (Issue #21)

白色 LED の SPD (128 波長点, 380–730nm, CIE 1931 2° CMF、Y=100 正規化) を Haar 変換し、同じ保存量 K で係数選別を比較した。光源自体の白 (色度 xy と照度) と、照らされた物の色 (未知の反射率パッチ 48 枚に対する最大 ΔE00、基準白は元の SPD の完全拡散面で共通) を分けて報告する。寄与スコアは白点のみ (contribW) と訓練パッチ平均 (contribP) の 2 版で、報告は素性のテストパッチで測る。uniform は等間隔標本+線形補間。

${xTable}

**読み取り**:
- 寄与選別は相対 L2 では magnitude が全 SPD・K で最適で、寄与法がそれを上回ることはない (同値はある)。未知パッチの最大 ΔE00 では、wavelet 3 手法のうち最小値を記録した回数 (同点は重複計上) が contribP 16 / contribW 12 / magnitude 8 と寄与法が多く、特に violet は K≥4 の全予算で contribP が magnitude を下回る (K=8: 3.45 vs 8.48、K=16: 0.79 vs 2.44)。ただし SPD 種だけでなく K にも依存し、neutral は K=4/8/32/64 で勝ち K=2/16 で負け、cool は K=8/32 で負けるなど「cool/violet で勝ち neutral で負ける」と単純には分類できない。「大きい係数」と「色に効く係数」は一致せず、寄与選別のゲインは SPD・K に依存して限定的で、常に勝つわけではない (下表と JSON 参照)。
- 青ピーク比 (430–475nm 最大値/元): K=16 で magnitude は概ね 0.92–0.98 と保たれる。ピークそのものは粗いレベルに乗りやすいため、問題はピーク高さよりもピーク周辺の肩と蛍光体側のバランス。
- 負値: 滑らかな蛍光体 SPD (cool/neutral/warm/violet) では Haar 復元に負値は出なかった (negCount=0 が 96/96 行)。一方、3 本の輝線からなる line-spectrum の laser ストレス SPD (450/532/638nm, sigma ~2nm で 2.76nm 格子の約 1 ビン) では低・中 K で負のリンギングが出た。magnitude の negMinRel は K=2/4/8/16 で -0.23/-0.27/-0.27/-0.14、negCount は K=16 で 79。寄与選別 (contribW/contribP) は負の裾を絶対値 0.021 以下に抑え、K=16 では negCount=0 になる (同 K の magnitude は 79)。uniform は輝線をサンプルしなければ負値を出さないが、それは輝線を取りこぼしているだけである。
- 輝線の圧縮は二極的: 狭い輝線は局在化に必要な係数数が多く、K≤16 ではリンギングと色誤差 (wavelet dEmax 11–54) が残るが、K=32 で wavelet 3 法ともほぼ正確になり (dEmax 0.11, relL2 0.002–0.004, 青ピーク 1.0, 負値 0)、K=64 では dEmax 0.00 になる。等間隔標本の uniform は輝線が標本間隔より狭いとピークを取りこぼし (低 K で bluePeakRatio=0, K≤32 の dEmax 83–112)、K=64 でも dEmax 16.5 と線スペクトルには本質的に不適。contribW と contribP は多くの K で同じ係数を選ぶが K=16 では差が出た (11.73 vs 15.92)。青ピーク比だけでは線スペクトルの圧縮品質を保てず、K=8 で magnitude が peak 0.855・dEmax 46.0・negMin -0.273、contribW が peak 0.130・dEmax 23.75・negMin -0.002 と、ピーク高と色誤差・リンギングがトレードオフになる。
- 復元時間 (1 回あたり平均、reps=${X.reps}): K=32 で wavelet 系 ~0.006ms、uniform は ~0.003ms と uniform の方が速いが、いずれも微小で 128 点では変換コストが誤差を支配しない。

## まとめ

1. ウェーブレットのスパース性は放射輝度場でも本物で、M 項近似の誤差はべき乗則で減衰する。指数は場の正則性とウェーブレットの消滅モーメント数で決まる (smooth: D4 が Haar の約 2 倍の指数)。
2. 分散ベースの適応 Haar サンプリングは、ナイーブな画素一様サンプリングに対して N ≤ ${sceneB.budgets[lastPixelWin]} で ${f2(minPixelGain)}〜${f2(maxPixelGain)} 倍の RMSE 改善。ただしオラクル固定解像度に対しては、エッジ主体の場で若干勝つ程度、滑らかな場では負ける。
3. 制御変量は、粗い平均が既知なら理論通り (1−ρ²) の分散削減。推定が必要でも中程度のレベルまでは負相関のおかげで大部分のゲインが残る。
4. 収縮では SURE がオラクルとほぼ同等のしきい値を選ぶ (σ=0.05, Haar: ${f3(dRatio("haar", 0.05, "sureSoft"))} 倍)。universal しきい値 4.39σ は過平滑化で、最適 τ は ${f2(dRow("haar", 0.05).tauOracleOverSigma)}σ 程度だった。
5. スケール別エネルギー指数は解析場で理論予測を確認 (滑らかな周期場: Haar ${f2(eRow("smoothPeriodic", "haar").exponent)} / D4 ${f2(eRow("smoothPeriodic", "d4").exponent)} (理論 2 / 4)、エッジ: ${f2(eRow("planeEdge", "haar").exponent)} / ${f2(eRow("planeEdge", "d4").exponent)} (理論 1))。ウェーブレット次数と場の正則性の関係が直接見える。
6. 次元の効果は大きい: 4D せん断ライトフィールドの近似指数 ${f3(F.slopes.lightfield4d)} は 2D の ${f2(F.slopes.image2d)} に比べて極端に悪い。一方、実効次元が 2 の diffuse ライトフィールドは M=${diffuseExact} で厳密に表現できる。せん断整列では真の視差で M=1024 厳密になるが、部分的な整列では指数は ${f3(fsRow(0.25).slope)} 程度のままである。
7. 積分では詳細係数を厳密に省略できる (消滅恒等式を 1e-14 で検証)。ブロック平均積分の分散は (1−ρ²) 倍で、レベル 5 では約 ${f3(G.varRatio[5])} 倍まで下がる。積分推定はバイアスがゼロなので、画像再構成と違い分割は細かいほど良い。
8. 残差レンダリングは遅い動きで有効 (10% の係数で独立レンダリングより ${f2(hRow(0.005, "haar", 0.1, "independent") / hRow(0.005, "haar", 0.1, "anchored"))} 倍良い) が、速い動きでは小予算で逆転する。有効性は「動き」と係数予算の比で決まる。キーフレーム再初期化は速い動きの回帰を k を小さくするほど消すが、遅い動きでは再利用の利得も消す。残差比による適応規則 (θ=0.2) は 1 つの規則で両方の最良固定 k を選べる。
9. ウェーブレット × マルチグリッド: D4 対角前処理で CG 95→${iRow("pcg-d4").iterations} 反復、マルチグリッドは ${iRow("mg-bilinear").iterations} (Haar 転送でも ${iRow("mg-haar").iterations})、MGPCG は ${iRow("mgpcg").iterations}。前処理の重みは理論形の推測ではなく厳密な対角計算が必要だった。変係数でも: 滑らかな a で PCG-D4 ${ivcRow("smooth a", "pcg-d4").iterations} 反復・MG ${ivcRow("smooth a", "mg-bilinear").iterations}、1000:1 コントラストで MG-Haar ${ivcRow("high contrast 1000:1", "mg-haar").iterations} (双一次 ${ivcRow("high contrast 1000:1", "mg-bilinear").iterations})、異方性では点スムーザ MG が破綻するが、線スムーザを入れると ${ivcRow("anisotropic 1:1e-3", "mg-line-haar").iterations} 反復で収束する。
10. 重み付き積分ではフィルタより細かい詳細係数が厳密に消える (box: レベル 0–2 の寄与が 0)。詳細を捨てたブロック平均は plain MC の ${Math.round(jEst.plain.variance / jEst.blockMean.variance)} 倍、重みに沿った重点サンプリングは ${Math.round(jEst.plain.variance / jEst.importance.variance)} 倍低分散。係数ビューは「何を省略できるか」と「どこにサンプルを置くか」の両方を説明する。
11. 可視性マスク: 保守的幾何テストで V テストを 16384→${kRow("hierarchical conservative").visibilityTests} に減らし、シェーディングを ${(100 * kRow("hierarchical conservative").skippedFraction).toFixed(1)}% 省略して誤差 0。サンプル点ベースのマスクは V テストを削減できず、中心 1 点では ${(100 * kRow("hierarchical center-sample").relError).toFixed(1)}% の誤差を出す。可視性の有意係数は境界長に比例して増える。ソフトシャドウでは厳密な保守的上界により τ=0 で誤差 0、τ=0.1 で省略 ${(100 * ksRow(0.1).skippedFraction).toFixed(1)}%・誤差 ${sci(ksRow(0.1).relError)}。
12. 移流の適応時間発展: 最終フレームは 5% の係数でほぼ完全に圧縮できる (誤差 ${sci(lRow("haar", 0.05).posthocError)} vs full ${sci(lRow("haar", 1).posthocError)}) が、毎ステップ剪定すると ${sci(lRow("haar", 0.05).adaptiveError)} (Haar) / ${sci(lRow("d4", 0.05).adaptiveError)} (D4) まで悪化する。時間方向の RD 配分は均質な列では gain ${f3(rdRow("pan", 8192).gain)}、異種内容では ${f3(rdRow("mixed", 8192).gain)} まで改善する。一方、歪み目標の RD 停止規則は固定レートに勝てない (gain ${f2(Math.min(...ARD.map((r) => r.gain)))}–${f2(Math.max(...ARD.map((r) => r.gain)))})。
13. 係数支持の再利用: 支持の重なりは遅い動きで Jaccard ${f3(mRow(0.005, "haar", 0.02).jaccard)}–${f3(mRow(0.005, "haar", 0.25).jaccard)} だが、値を再利用すると独立レンダリングより悪化する (5%: ${sci(mRow(0.005, "haar", 0.05).mask)} vs ${sci(mRow(0.005, "haar", 0.05).independent)})。周期的リフレッシュで改善しても上限は独立レンダリングで、残差方式 (${sci(mRow(0.005, "haar", 0.05).residual)}) には届かない。時間的コヒーレンスは支持ではなく値の残差として使うべき。
19. 2D 半粗格子化の cross-repo 検証: provable-skips が報告する発散 (ρ 13–95) は標準スムーザでは再現せず、4 構成すべて収束した (ρ ${f3(tRow("both", "point").rho)}–${f3(tRow("y", "line-y").rho)})。彼らのスムーザは記号ベースの近似で、発散はその定義に由来する可能性が高い。
18. 時空間 3D 変換は遅い動きで全予算フレーム独立より良い (gain ${f2(sRow(0.005, 64).gain)}–${f2(sRow(0.005, 4096).gain)}) が、速い動きでは大きい予算で負ける (${f2(sRow(0.02, 4096).gain)})。時間的コヒーレンスの恩恵は動きと予算が小さい領域に集中する。
17. 3D ポアソン (32³) でも MG は ${rRow("mg-bilinear").iterations} サイクル・MGPCG ${rRow("mgpcg").iterations} 反復で、次元による反復数の増加は小さい。Haar 転送は双一次より劣り、ウェーブレット対角前処理は素の CG (${rRow("cg").iterations}) より悪い (右辺が数モードの和のため)。前処理が常に得とは限らない。
15. GPU カーネル: 融合 1 パス化で 2 パス版の ${f2(minNF)}–${f2(maxNF)} 倍。N=4096 で約 ${f4(gpu(4096, "fused"))} ms (実効 ${Math.round(gpu(4096, "gb"))} GB/s、理論の ${Math.round((100 * gpu(4096, "gb")) / 504)}%)。float4 入出力・共有メモリ・複数行タイルはいずれも融合と同等で、帯域律速が確認された。マルチレベルは ping-pong 化で ${f4(gpu(4096, "multipp"))} ms (コピー版 ${f4(gpu(4096, "multi"))})、float4 化は ${f4(gpu(4096, "multippv"))} ms で頭打ち。float4 化は N=512 で 1 割程度、帯域律速の N=4096 では効果なし。共有メモリ版も融合と同等 (差は計測揺らぎ)。\n14. 部分帯域の低ランク: エッジ主体の場では M 項近似が勝つ (K=2048 で ${sci(nRow("scene", "haar", 2048).mTerm)} vs ${sci(nRow("scene", "haar", 2048).lowRank)}) が、滑らかな場の高予算では低ランクが勝つ (K=2048 で ${sci(nRow("smooth", "haar", 2048).lowRank)} vs ${sci(nRow("smooth", "haar", 2048).mTerm)})。ハイブリッドは scene で回帰せず、smooth の K=2048 で両方を上回る (D4 で ${sci(nRow("smooth", "d4", 2048).hybrid)})。低ランクはスパース性と相補的である。
16. 時間重み付き積分: 重みの非零ウェーブレット係数は ${Q.total - Q.zeroD}/${Q.total} (${f2((100 * (Q.total - Q.zeroD)) / Q.total)}%) だけ。寄与ベースの剪定は M=1024 で誤差 0、M=16 でも ${sci(qRow(16).weighted)} で、大きさによる M 項近似 (${sci(qRow(16).plain)}) より ${Math.round(qRow(16).plain / qRow(16).weighted)} 倍良い。同じサンプル数では w に沿った重点サンプリングが RMSE ${sci(Math.sqrt(Q.estimators.rows[1].importance.mse))} と圧勝し、粒子ベースの係数剪定 (${sci(Math.max(...Q.estimators.rows[1].pruned.map((p) => Math.sqrt(p.mse))))}) は使えない。
15. 係数ごとの重点サンプリング (q_λ ∝ |ψ_λ|, n_λ ∝ σ_λ) は適応分割に大きく負ける (scene, N=65536: ${sci(oRow("scene", 65536).isThreshold)} vs ${sci(oRow("scene", 65536).adaptive)})。オラクル支持でも救えない。効果があるのは係数空間の IS ではなく階層分割 (B) と、積分サンプル分布に対する IS (J) である。
20. 単一サンプル四分木: 分割時 2 点 + 隣接差分散なら smooth は全予算で 8 サンプルパイロットを上回る (256: 0.0327 vs 0.0460、8192: 0.0095 vs 0.0114)。エッジ主体 (scene) ではパイロットが勝つ (8192: 0.0603 vs 0.0743)。中央値ロバスト化は効かず、プール分散は代替にならない (0.0407)。パイロットは低予算の局所分散を得る手段で、予測器の良し悪しは場の正則性と分散推定の細かさに依存する。
21. ベースレベル: 単一サンプル開始ではベースの細かさが効く。b5 (4×4) は smooth/checker でパイロットを全予算で上回る (smooth 4096: 0.0079 vs 0.0155、checker 4096: 0.2705 vs 0.3268)、scene も 4096/8192 で同等以上 (16384 のみ 0.0559 vs 0.0506 とわずかに負ける)。b3 の gap はロバスト化ではなくマップの粗さ。予算が許す限りベースを細かくする。
22. 予算適応ベース: ベース点数を予算の 50% 以下に抑えた最も細かいベース (q50) は、2048 以降でパイロットを 3 場すべてで上回る (scene 16384: 0.0475 vs 0.0535、smooth: 0.0040 vs 0.0083、checker: 0.1641 vs 0.2438)。q25 より 512/2048/8192/32768 で良く、16384/65536 では同じベースになる。256/512/1024 の checker だけパイロットが良い。分割 4 点は scene の 16384 以外で不利。
23. 3D オクトリー: 単一ベース + 2 分割は smooth を全予算で上回り、scene も 65536 で pilot を上回る (${f4(b3dMode("scene", "one-q50").rmse.at(-1))} vs ${f4(b3dMode("scene", "pilot").rmse.at(-1))}) が、checker では 32768 まで pilot が良い (${f4(b3dAt("checker", "pilot", 32768))} vs ${f4(b3dAt("checker", "one-q50", 32768))})。ベース 8 点版は checker の 65536 でのみ逆転 (${f4(b3dMode("checker", "one-n8-q50-s2").rmse.at(-1))} vs ${f4(b3dMode("checker", "pilot").rmse.at(-1))}) し、scene/smooth では単一ベースに劣る。3D では 2D の finest-base 単一サンプル recipe は smooth/scene には転移するが、斜め不連続の checker には 8 ベース点か pilot が必要。
24. 3D ベースサンプル数 (1/2/4/8, split 2): smooth/scene は one-n1 が全予算で最良 (scene 65536: ${f4(b3dSweepMode("scene", "one-n1-q50-s2").rmse.at(-1))} vs one-n8 ${f4(b3dSweepMode("scene", "one-n8-q50-s2").rmse.at(-1))}、smooth: ${f4(b3dSweepMode("smooth", "one-n1-q50-s2").rmse.at(-1))} vs one-n4 ${f4(b3dSweepMode("smooth", "one-n4-q50-s2").rmse.at(-1))})。checker は one-n1 が全予算で最悪、one-n8 が 1024/2048/8192/16384/65536 で最良、one-n4 が 4096/32768 で最良 (32768: ${f4(b3dSweepAt("checker", "one-n4-q50-s2", 32768))} vs one-n8 ${f4(b3dSweepAt("checker", "one-n8-q50-s2", 32768))})、one-n2 は最良にならない。pilot は 32768 まで checker で最良 (32768: ${f4(b3dAt("checker", "pilot", 32768))} vs one-n4 ${f4(b3dSweepAt("checker", "one-n4-q50-s2", 32768))} 僅差) で、one-n8 は 65536 でのみ逆転 (${f4(b3dSweepMode("checker", "one-n8-q50-s2").rmse.at(-1))} vs ${f4(b3dMode("checker", "pilot").rmse.at(-1))})。checker の最適ベース数は予算依存で、4 と 8 の選択が残る。
25. 3D ベース 4/8 × 分割 2/4: scene は split 4 が split 2 より全予算で良い (n8-s4 65536: ${f4(b3dSplitMode("scene", "one-n8-q50-s4").rmse.at(-1))} vs n8-s2 ${f4(b3dSplitMode("scene", "one-n8-q50-s2").rmse.at(-1))}) だが n1/s2 の one-q50 は 0.0373 で最良。smooth は n4-s2 が全予算で最良 (65536: ${f4(b3dSplitMode("smooth", "one-n4-q50-s2").rmse.at(-1))} vs n4-s4 ${f4(b3dSplitMode("smooth", "one-n4-q50-s4").rmse.at(-1))}) で split 4 は基本的に不利。checker は n8-s4 が 1024–32768 で最良 (32768: ${f4(b3dSplitAt("checker", "one-n8-q50-s4", 32768))} vs n8-s2 ${f4(b3dSplitAt("checker", "one-n8-q50-s2", 32768))} / n4-s2 ${f4(b3dSplitAt("checker", "one-n4-q50-s2", 32768))})、65536 では n8-s2 が最良 (0.3420 vs n8-s4 0.3457)。split 4 は checker の中予算と scene を改善し、smooth と 65536 checker では split 2 が勝つ。n1 vs n8 と split 2 vs 4 の選択器/予算規則が残る。
26. 3D 64 サンプルプローブ選択: 4^3=64 の bigFraction (0.25 超の隣接差) は scene ${f4(b3dSelectorField("scene").probeBigFraction)} / smooth ${f4(b3dSelectorField("smooth").probeBigFraction)} / checker ${f4(b3dSelectorField("checker").probeBigFraction)} で、閾値 0.1 が完全分離。low-frequency は n1/s2 55% cap、high-frequency は pilot (<=16384)、n8/s4 (32768)、n8/s2 51% cap (65536) を選ぶ。selector は全予算・全場で oracle との差が最大 ${f4(b3dSelectorMaxGap)} (scene 4096: ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).rmse)} vs ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).oracle)}) で 3e-3 内の near-oracle、smooth はほぼ oracle、checker は 0.0000–0.0012。64 点控除時に 50% cap のままだと 65536 のベース格が落ちるため 51/55% cap が必須。B3D-4 の near-oracle 性は最大 gap ${f4(b3dSelectorMaxGap)} (scene 4096: ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).rmse)} vs ${f4(b3dSelectorField("scene").selector.find((s) => s.budget === 4096).oracle)}) だが、low-frequency 4096/32768 scene は n1/s2 のため oracle より 0.0017–0.0024 高い。B3D-5 が median/range のスケール不変プローブで scene を piecewise-smooth と判定し、65536 未満は n1/s4-55、65536 は n1/s2-55 を選ぶことでこのギャップを閉じ、スケール 0.25–2 でもレジームを保つ。

27. 3D スケール不変 2 レジームプローブ: 4^3=64 の \`edgeMedianRatio\` (隣接差の中央値 / range) は scene ~0.037 / smooth ~0.275 / checker ~1.000 で、0.15/0.5 が piecewise-smooth / smooth / high-frequency を分ける。piecewise-smooth は n1/s4-55 (65536 未満) と n1/s2-55 (65536)、smooth は n1/s2-55、high-frequency は pilot/n8-s4/n8-s2-51 を選ぶ。selector は全予算・全場で oracle との差が最大 ${f4(b3dProbeMaxGap)} (scene 1024: ${f4(b3dProbeScene1024.rmse)} vs ${f4(b3dProbeScene1024.oracle)}) で near-oracle、スケール 0.25–2 でもレジームは不変。残るのは real/volumetric 3D への汎化と、high-frequency での n1 vs n8 / split 2 vs 4 の選択。

## 限界と今後

- 対象は 2D の合成放射輝度場と小さな合成ライトフィールドで、実際のパストレーシングの高次元積分ではない。ウェーブレットは画像平面・半球・ライトフィールドなど、どの定義域に適用するかで意味が変わる。
- 適応サンプリングのリスク推定は経験的なヒューリスティックで、最適という保証はない。レート歪み最適化 (分割とサンプル配分の同時最適化) は今後の課題。単一サンプル予測の分散推定も 2D 128×128 の合成場のみで、3D の斜め不連続 (checker) では単一ベースが pilot に負け、8 ベース点でも 65536 のみ逆転する。1/2/4/8 のスイープでは n1 が smooth/scene、n8/n4 が checker の大半/中予算で最良になり、4/8 × 2/4 では n8/split4 が checker の 32768 まで、n8/split2 が 65536 で最良。n1/s2 は smooth/scene で最良のまま。64 点プローブ選択は B3D-4 で near-oracle (最大 gap ${f4(b3dSelectorMaxGap)}) だが low-frequency 4096/32768 scene の 0.0017–0.0024 ギャップが残り、B3D-5 の median/range スケール不変プローブで scene を piecewise-smooth と判定し 65536 未満 n1/s4-55 / 65536 n1/s2-55 を選ぶことで near-oracle (最大 gap ${f4(b3dProbeMaxGap)})。n1 vs n8 と split 2 vs 4 の選択器/予算規則、pilot との低予算使い分け、real/volumetric 3D への汎化は未解決。3D/real scene の遮蔽・非線形視差、ベースレベル 5/6/7 や予算 50% キャップ下での局所分散推定の妥当性は未検証。
- 4D ライトフィールドは遮蔽なし・一定視差の合成で、実際の閉塞や非線形な視差は扱っていない。
- 収縮実験は iid ガウス雑音を仮定しており、モンテカルロ雑音の分布・画素間相関は近似している。
- 知覚的誤差・時間方向の再利用・デノイザとの組み合わせは評価していない。
- PGM/SVG 以外の出力はプレーンテキストで、画像ビューアが必要 (\`results/*.pgm\`)。
`;

writeFileSync(`${OUT}/results.md`, report);

console.log(`done in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

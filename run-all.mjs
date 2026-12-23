import { mkdirSync, writeFileSync } from "node:fs";
import { lineChart } from "./src/svgplot.mjs";
import { writePGM } from "./src/io.mjs";
import { runExpA } from "./experiments/expA_nonlinear_approximation.mjs";
import { runExpB, adaptiveSampleImage, groundTruthImage } from "./experiments/expB_adaptive_sampling.mjs";
import { runExpC } from "./experiments/expC_control_variate.mjs";

const OUT = "results";
mkdirSync(OUT, { recursive: true });

const t0 = performance.now();
console.log("exp A: nonlinear approximation ...");
const A = runExpA();
console.log("exp B: adaptive sampling ...");
const B = runExpB();
console.log("exp C: control variates ...");
const C = runExpC();

// ---------------------------------------------------------------- raw data
writeFileSync(`${OUT}/expA.json`, JSON.stringify(A, null, 2));
writeFileSync(`${OUT}/expB.json`, JSON.stringify(B, null, 2));
writeFileSync(`${OUT}/expC.json`, JSON.stringify(C, null, 2));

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

// ------------------------------------------------------------- reconstructions
const gt = groundTruthImage("scene");
writePGM(`${OUT}/scene_ground_truth.pgm`, gt.img, gt.N);
const ad = adaptiveSampleImage("scene", 4096, 123);
writePGM(`${OUT}/scene_adaptive_N4096.pgm`, ad.img, ad.N);
console.log(`adaptive leaves at N=4096: ${ad.leaves}`);

// ------------------------------------------------------------- markdown report
const f2 = (v) => Number(v).toFixed(2);
const f3 = (v) => Number(v).toFixed(3);
const f4 = (v) => Number(v).toFixed(4);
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

const report = `# 実験結果

\`node run-all.mjs\` により自動生成。擬似乱数は mulberry32 で固定されているため、すべての数値は再現可能。
詳細な生データは \`results/expA.json\`, \`results/expB.json\`, \`results/expC.json\`。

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
- それでも適応法は N ≤ ${sceneB.budgets[lastPixelWin]} の範囲では一様画素法より良く (${f2(minPixelGain)}〜${f2(maxPixelGain)} 倍の改善)、固定解像度オラクルとほぼ同等。可視化: \`scene_adaptive_N4096.pgm\` (適応, 400 リーフ) と \`scene_ground_truth.pgm\`。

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

## まとめ

1. ウェーブレットのスパース性は放射輝度場でも本物で、M 項近似の誤差はべき乗則で減衰する。指数は場の正則性とウェーブレットの消滅モーメント数で決まる (smooth: D4 が Haar の約 2 倍の指数)。
2. 分散ベースの適応 Haar サンプリングは、ナイーブな画素一様サンプリングに対して N ≤ ${sceneB.budgets[lastPixelWin]} で ${f2(minPixelGain)}〜${f2(maxPixelGain)} 倍の RMSE 改善。ただしオラクル固定解像度に対しては、エッジ主体の場で若干勝つ程度、滑らかな場では負ける。
3. 制御変量は、粗い平均が既知なら理論通り (1−ρ²) の分散削減。推定が必要でも中程度のレベルまでは負相関のおかげで大部分のゲインが残る。

## 限界と今後

- 対象は 2D の合成放射輝度場で、実際のパストレーシングの高次元積分ではない。ウェーブレットは画像平面・半球・ライトフィールドなど、どの定義域に適用するかで意味が変わる。
- 適応サンプリングのリスク推定は経験的なヒューリスティックで、最適という保証はない。レート歪み最適化 (分割とサンプル配分の同時最適化) は今後の課題。
- 知覚的誤差・時間方向の再利用・デノイザとの組み合わせは評価していない。
- PGM/SVG 以外の出力はプレーンテキストで、画像ビューアが必要 (\`results/*.pgm\`)。
`;

writeFileSync(`${OUT}/results.md`, report);

console.log(`done in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

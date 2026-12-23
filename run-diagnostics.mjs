// Runs the three verification diagnostics and writes results/diagnostics.md.
// Usage: node run-diagnostics.mjs

import { mkdirSync, writeFileSync } from "node:fs";
import { runEAsymptotics } from "./diagnostics/expE_asymptotics.mjs";
import { runBDecomposition } from "./diagnostics/expB_decomposition.mjs";
import { runCCovariance } from "./diagnostics/expC_covariance.mjs";
import { runBRateDistortion } from "./diagnostics/expB_rate_distortion.mjs";
import { runCheckerSparsity } from "./diagnostics/checker_sparsity.mjs";
import { runExpA } from "./experiments/expA_nonlinear_approximation.mjs";

const f2 = (v) => Number(v).toFixed(2);
const f3 = (v) => Number(v).toFixed(3);
const f4 = (v) => Number(v).toFixed(4);
const sci = (v) => v.toExponential(2);
const table = (header, rows) =>
  [`| ${header.join(" | ")} |`, `| ${header.map(() => "---").join(" | ")} |`, ...rows.map((r) => `| ${r.join(" | ")} |`)].join("\n");

mkdirSync("results", { recursive: true });

const E = runEAsymptotics();
const B = runBDecomposition();
const C = runCCovariance();
const RD = runBRateDistortion();
const S = runCheckerSparsity();
const A = runExpA();

const eBy = (field, bank) => E.find((r) => r.field === field && r.bank === bank).exponent;

const eTable = table(
  ["場", "Haar", "D4", "備考"],
  [
    ["gauss (非周期)", f2(eBy("gauss", "haar")), f2(eBy("gauss", "d4")), "トーラス境界で微分不連続"],
    ["gaussTor (周期)", f2(eBy("gaussTor", "haar")), f2(eBy("gaussTor", "d4")), "境界で滑らか"],
    ["sinusoid (帯域制限)", f2(eBy("sinusoid", "haar")), f2(eBy("sinusoid", "d4")), "完全に滑らか"],
  ],
);

const bTable = table(
  ["場", "N", "手法", "リーフ数", "MSE (実測)", "バイアス", "分散", "モデル", "最適配分"],
  B.map((r) => [
    r.field,
    r.budget,
    r.method,
    Math.round(r.leaves),
    f4(r.mse),
    f4(r.bias),
    f4(r.varActual),
    f4(r.model),
    f4(r.oracleAlloc),
  ]),
);

const cTable = table(
  ["j", "Var(mu_g)", "Var(残差)", "Cov", "Cov/Var(mu_g)", "Var(合計)", "分散比"],
  C.map((r) => [r.level, sci(r.vMu), sci(r.vRes), sci(r.cov), f3(r.covOverMuG), sci(r.vTot), f3(r.ratioToPlain)]),
);

const rdConfigs = [...new Set(RD.map((r) => r.config))];
const rdKeys = [...new Set(RD.map((r) => `${r.field}|${r.budget}`))];
const rdRatio = (field, budget, cfg) =>
  RD.find((r) => r.field === field && r.budget === budget && r.config === cfg).ratio;
const rdTable = table(
  ["場", "N", ...rdConfigs],
  rdKeys.map((key) => {
    const [field, budget] = key.split("|");
    return [field, budget, ...rdConfigs.map((cfg) => f3(rdRatio(field, Number(budget), cfg)))];
  }),
);

const exactM = (field, bank) => {
  const row = A.rows.find((r) => r.field === field && r.bank === bank && r.relError < 1e-12);
  return row ? row.keep : "-";
};
const sTable = table(
  ["基底", "非零詳細係数", "Exp A で誤差 < 1e-12 になる M"],
  S.map((r) => [r.bank, r.details, exactM("checker", r.bank)]),
);

const bScene = (N) => B.filter((r) => r.field === "scene" && r.budget === N);
const bSmooth = (N) => B.filter((r) => r.field === "smooth" && r.budget === N);
const aOf = (rows) => rows.find((r) => r.method === "adaptive");
const uOf = (rows) => rows.find((r) => r.method.startsWith("uniform"));
const tOf = (rows) => rows.find((r) => r.method === "two-stage");
const bfOf = (rows) => rows.find((r) => r.method === "breadth-first");

const report = `# 検証・考察メモ

\`node run-diagnostics.mjs\` により自動生成。各セクションは results.md の該当実験に対する追加検証で、疑問点を数値で決着させるためのもの。

## E: D4 の指数はなぜ 4 にならなかったのか

当初の説明「漸近域が短い」を検証するため、N=1024 でレベル 1–4 の回帰指数を比較した。

${eTable}

**結論**: 非周期ガウスでは D4 が ${f2(eBy("gauss", "d4"))} にとどまるのに対し、境界で滑らかな周期ガウスでは ${f2(eBy("gaussTor", "d4"))}、帯域制限された正弦波では ${f2(eBy("sinusoid", "d4"))} になる。原因は漸近域の短さではなく、**トーラス境界での微分不連続**だった。Haar はどの場でもほぼ 2 (理論 2p = 2) で安定しており、次数の差は滑らかさのクラスに正しく対応している。

## B: 適応法の誤差はどこから来るか

最終分割のリーフごとに真の分散 D_b² を 512² の真値から計算し、MSE = バイアス + 分散 に分解した。「最適配分」は同じ分割・同じ総サンプル数で n_b ∝ √(A_b D_b²) の最適配分をした場合の MSE。

${bTable}

**結論**:
- モデル (バイアス+分散) は実測 MSE とおおむね 10% 以内で一致し、分解は妥当。
- 適応法は同一分割上の最適配分とほぼ同じ MSE (例: scene N=4096 で ${f4(aOf(bScene(4096)).mse)} vs ${f4(aOf(bScene(4096)).oracleAlloc)})。**配分はほぼ最適**で、残る差は分割の粗さ (バイアス)。
- smooth N=1024 では適応のバイアス ${f4(aOf(bSmooth(1024)).bias)} が一様法の ${f4(uOf(bSmooth(1024)).bias)} の約 7 倍。滑らかな場では細かい格子の方がバイアスが小さく、これが負けの原因である。
- scene では逆に適応の分散が一様法より 2〜6 倍小さく、バイアスの増加を上回って勝っている。
- 2 段階サンプラー (層化パイロット → 最適剪定 → 配分) は smooth のバイアスを適応法より 3〜4 割減らす (N=1024: ${f4(tOf(bSmooth(1024)).bias)} vs ${f4(aOf(bSmooth(1024)).bias)}) が、パイロット解像度が上限になり一様法 (${f4(uOf(bSmooth(1024)).bias)}) には届かない。scene では適応法より悪化する (N=4096 MSE ${f4(tOf(bScene(4096)).mse)} vs ${f4(aOf(bScene(4096)).mse)})。パイロット比率を 0.75 に上げても smooth は一様法の約 1.6 倍で、適応法の置き換えにはならない。
- 幅優先 (面積優先) 分割は分散貪欲より悪い (smooth N=1024 MSE ${f4(bfOf(bSmooth(1024)).mse)} vs ${f4(aOf(bSmooth(1024)).mse)})。予算が限られると混合レベルの分割になり、面積の大きいブロックが残ってバイアスが下がらないため。分割順序の中では分散貪欲が最良で、オラクル一様格子との差は「リーフ数が一様格子より一桁少ない」ことに由来する。

## C: 制御変量の誤差相殺

\`estimated control\` の分散がなぜ exact control に近いのかを成分ごとに測定した (600 シード)。

${cTable}

**結論**: **Cov / Var(mu_g) ≈ −1** が全レベルで成立している。ブロック平均の推定誤差は mu_g_hat と残差平均に逆符号で入るため、合計の分散ではほぼ完全に相殺される。したがって「粗い平均の推定コスト」は見かけほど大きくない。j=5 ではブロックあたり 1 サンプルになり推定が雑になるため、相殺は不完全になり分散比も悪化する。

## B2: レート歪み基準は効くか

分割基準を「分割によるバイアス削減 / サンプル」対「追加 1 サンプルによる分散削減 / サンプル」の比較に置き換え、分割コスト K も振った。値は adaptive RMSE / best uniform RMSE (1 未満で適応法が勝ち)。

${rdTable}

**結論**:
- RD 基準は K=8 では分散基準と**完全に同一**の結果になる (リーフ数・消費サンプル数まで一致: 400 リーフ / 4096 サンプルなど)。K=8 では比較が常に分割側で勝つため、停止条件が一度も発火しない。
- K を 4, 2 に下げるとむしろ悪化する (smooth N=16384 で RD K=2 は ${f2(rdRatio("smooth", 16384, "rate-distortion, K=2"))} 倍、K=8 は ${f2(rdRatio("smooth", 16384, "variance, K=8"))} 倍)。「分割コスト 4K が細分化を妨げている」という仮説は棄却される。
- したがって smooth 場のギャップは分割基準ではなく、分割戦略 (必要な場所だけを深くする混合レベルの分割) と全リーフを同じ深さにするオラクル一様格子の構造差に由来する。基準の変更では埋まらない。

## Checker: なぜ Haar で M=16384 厳密なのか

${sTable}

**結論**: checker の非零詳細係数は Haar で ${S.find((r) => r.bank === "haar").details} 個しかない。Exp A の M=16384 はこれを上回るので、誤差が機械精度になるのは自然である。D4 はサポートが広く ${S.find((r) => r.bank === "d4").details} 個必要で、厳密になるのは M=${exactM("checker", "d4")} 以降。
`;

writeFileSync("results/diagnostics.md", report);
console.log("wrote results/diagnostics.md");

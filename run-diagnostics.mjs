// Runs the three verification diagnostics and writes results/diagnostics.md.
// Usage: node run-diagnostics.mjs

import { mkdirSync, writeFileSync } from "node:fs";
import { runEAsymptotics } from "./diagnostics/expE_asymptotics.mjs";
import { runBDecomposition } from "./diagnostics/expB_decomposition.mjs";
import { runCCovariance } from "./diagnostics/expC_covariance.mjs";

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

const bScene = (N) => B.filter((r) => r.field === "scene" && r.budget === N);
const bSmooth = (N) => B.filter((r) => r.field === "smooth" && r.budget === N);
const aOf = (rows) => rows.find((r) => r.method === "adaptive");
const uOf = (rows) => rows.find((r) => r.method.startsWith("uniform"));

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

## C: 制御変量の誤差相殺

\`estimated control\` の分散がなぜ exact control に近いのかを成分ごとに測定した (600 シード)。

${cTable}

**結論**: **Cov / Var(mu_g) ≈ −1** が全レベルで成立している。ブロック平均の推定誤差は mu_g_hat と残差平均に逆符号で入るため、合計の分散ではほぼ完全に相殺される。したがって「粗い平均の推定コスト」は見かけほど大きくない。j=5 ではブロックあたり 1 サンプルになり推定が雑になるため、相殺は不完全になり分散比も悪化する。
`;

writeFileSync("results/diagnostics.md", report);
console.log("wrote results/diagnostics.md");

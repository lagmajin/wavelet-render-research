# 研究テーマと進め方のルール

このリポジトリで扱う研究テーマの優先度と、作業の進め方を定める。
実験・診断を追加するときは、必ずどれかのテーマに紐づける。

## 優先度付きテーマ

| 優先度 | 研究テーマ | 期待する成果 | 状態 |
| --- | --- | --- | --- |
| S | Wavelet Integral Skipping | 積分計算の省略 | 部分 (実験 G, J) |
| S | Wavelet Residual Rendering | 差分だけを再計算 | 部分 (実験 H) |
| S | Wavelet × Monte Carlo | サンプル数の削減 | 部分 (実験 B, C) |
| S | Wavelet × Multigrid | 流体圧力計算の高速化 | 部分 (実験 I) |
| A | Wavelet × Low Rank | 多次元関数の圧縮 | 部分 (実験 A, F, N) |
| A | Wavelet Transport | 移流計算の省略 | 部分 (実験 L) |
| A | Wavelet Visibility | 不可視領域の計算省略 | 部分 (実験 K) |
| A | Wavelet × Temporal Coherence | フレーム間の再計算削減 | 部分 (実験 M) |
| B | Wavelet GPU Kernel | GPU実行効率の検証 | 部分 (実験 P) |

## 作業開始時のチェック

1. 作業開始時に GitHub Issues と未マージ PR を確認する (`gh issue list` / `gh pr list`)。
   出典はどこでもよい (raytracing-research、このリポジトリ、メイン、その他)。
   実測結果・反例・追加研究依頼があれば研究計画に反映する。ただし**反映は害がない場合に限る**:
   進行中の研究を中断・破壊しない、既存の実験と重複しない、検証可能であること。
   害があると判断したものは backlog.md に記録し、次の問いとして後で扱う。
   そのうえで README の表、既存のノート、参照元の実験表 (9 節) を読み、
   **まだやっていない問い**を選ぶ。重複禁止。
2. Issue や PR を確認した場合は、対応方針・研究計画・保留理由を GitHub のコメントで返信する。
3. 検証が完了したら、実験番号・コミット・結論を報告する。

## 進め方のルール

総合考察は docs/synthesis.md にまとめる (肯定・否定・未解決・方法論)。

1. 着手は S → A → B の順。同じ優先度の中では表の順に上から。
2. 1 テーマにつき 1 つ以上の実験または診断を追加し、`results/` に数値と再現コマンドを残す。
3. 主張には必ず検証を付ける: テスト、診断、Node/Julia の比較出力など、会話とリポジトリの両方で確認できる形にする。
4. テーマの状態を上の表で更新する (未着手 → 部分 → 完了)。
5. 表にないテーマは、先にこの表へ追加してから着手する。
6. 数値は固定シードで再現可能にする (`node run-all.mjs`, `node run-diagnostics.mjs`)。
7. 理論的な主張は `docs/theory.md` に、実験結果は `results/results.md` にと、置き場所を分ける。

## テーマと既存成果の対応

| テーマ | 既存の成果 | 次の一手 |
| --- | --- | --- |
| Wavelet × Monte Carlo | 実験 B (適応 Haar), 実験 C (制御変量), 実験 O (係数ごとの IS), 診断 (バイアス/分散分解, レート歪み基準, 2 段階サンプラー) | 係数 IS は劣ると確認; 適応分割の構造改善 |
| Wavelet × Low Rank | 実験 A, F (4D・せん断・遮蔽), N (部分帯域 SVD・ハイブリッド) | 視差推定の自動化、層分解 |
| Wavelet Integral Skipping | 実験 G (消滅恒等式), 実験 J (重み付き積分・SNR 剪定), 実験 Q (時間重み・推定器比較) | 適応しきい値、時間方向の構造 |
| Wavelet Residual Rendering | 実験 H (残差の有意係数のみ再計算, キーフレーム再初期化, 適応間隔) | 動き補償との組合せ |
| Wavelet × Multigrid | 実験 I (2D), 実験 R (3D 異方性, 線スムーザ, セミコアーセニング, Galerkin), 実験 T (cross-repo 再現) | 3D 変係数、スムーザ定義の切り分け |
| Wavelet Transport | 実験 L (適応時間発展, RD 配分, RD 停止規則, 誤差フィードバック) | 異種内容での誤差フィードバック配分 |
| Wavelet Visibility | 実験 K (マスク, ソフトシャドウ, 3D, 時間発展), 実験 U (ボリューム透過率) | 煙などの多散乱ボリューム、境界の適応化 |
| Wavelet × Temporal Coherence | 実験 M (支持集合の再利用), 実験 S (時空間 3D 変換, 動き補償) | 遮蔽を伴う動き補償、適応せん断推定 |
| Wavelet GPU Kernel | 実験 P (融合 1 パス・float4・共有メモリ・マルチレベル) | 非分離カーネル、マルチレベル融合、帯域の追跡 |

## 現行のパイプライン

- `node run-all.mjs` -- 実験 A–F とレポート・図の生成
- `node run-diagnostics.mjs` -- 検証診断 (バイアス/分散分解、誤差相殺、指数の要因分離、レート歪み基準、checker のスパース性)
- `julia julia/run_all.jl` + `node julia/compare.mjs` -- Julia 移植の数値一致検証

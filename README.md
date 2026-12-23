# wavelet-render-research

ウェーブレット多重解像度解析を使ってレンダリングの計算量を削減する、というテーマの数学的・数値的研究リポジトリ。
外部依存ゼロの Node.js (ESM) で実装し、全実験を `node run-all.mjs` で再現できる。
研究テーマの優先度と進め方は [RULES.md](RULES.md) を参照。

## 研究課題

1. **表現**: 放射輝度場はウェーブレット基底でどの程度スパースに表現できるか。最良 M 項近似の誤差はどの速さで減衰するか。
2. **サンプリング**: スパース性をモンテカルロ積分のサンプル配分にどう活かせるか (適応分割)。
3. **分散削減**: 粗い多重解像度近似を制御変量として使うと分散はどこまで下がるか。粗い平均の推定コストはどう響くか。
4. **統計とスケール**: 雑音下でのウェーブレット収縮はどれだけ最適か。スケール別エネルギーは理論どおり減衰するか。次元を上げると何が起きるか (4D ライトフィールド)。

## 実験 A: 非線形近似 (圧縮)

256×256 の合成放射輝度場を Haar / Daubechies-2 で 6 レベル分解し、大きい詳細係数 M 個だけで再構成した。

誤差減衰指数 (log-log 傾き, M ∈ [64, 8192]):

| 場 | Haar | Daubechies-2 |
| --- | --- | --- |
| scene (エッジ+テクスチャ) | -0.80 | -0.86 |
| smooth (ガウス混合) | -0.56 | -1.02 |
| checker (不連続だらけ) | -0.37 | -0.32 |

滑らかな場では消滅モーメントの多い D4 が Haar の約 2 倍の指数で減衰する。不連続が支配的な場では次数を上げても改善しない。画像のウェーブレット係数がべき乗則で減衰する、という古典的な事実の数値的確認。

## 実験 B: 適応 Haar サンプリング

128×128 の画像をクアッドツリーで分割し、`面積 × ブロック内分散` の大きいリーフから順に分割する。全サンプルは最終リーフで再利用する (破棄しない)。残り予算は分散最適配分 `n_b ∝ sqrt(area_b · var_b)` で使う。

- 画素一様サンプリング比: N=4096 で RMSE 0.0704 vs 0.1351 (scene, 約 1.9 倍改善)。
- オラクル固定解像度 (各 N で最良レベル) 比: scene では N=16384 で 7% 改善、N=65536 では 2% 劣る。
- smooth 場では固定解像度オラクルに 1.5〜2 倍負ける。滑らかな場では「細かい格子に薄く」が最適で、分散推定 (n≥2) を必要とする適応法はそこに届きにくい。

## 実験 C: 多重解像度制御変量

`μ = μ_g + E[f − g]` (g はレベル j の Haar 射影)。N=4096, N0=1024, 300 シード。分散比 (1 未満が改善):

| j | ρ² | exact control | 理論 (1−ρ²)(N0+N)/N | estimated control |
| --- | --- | --- | --- | --- |
| 1 | 0.096 | 1.064 | 1.130 | 1.072 |
| 2 | 0.470 | 0.650 | 0.662 | 0.641 |
| 3 | 0.602 | 0.468 | 0.498 | 0.522 |
| 4 | 0.680 | 0.387 | 0.401 | 0.507 |
| 5 | 0.793 | 0.267 | 0.259 | 0.764 |

粗い平均が既知なら理論通り `(1−ρ²)` の分散削減。粗い平均をサンプルから推定しても、同じブロック平均が両項に逆符号で入る負相関のおかげで j≤4 では大部分のゲインが残る。j=5 (ブロックあたり 1 サンプル) では劣化する。

## 実験 D: ウェーブレット収縮 (デノイズ)

iid ガウス雑音を加えた scene 画像に対し、universal threshold / SURE / オラクルでしきい値を選び比較 (値は MSE/σ²)。

- SURE はオラクルとほぼ一致 (σ=0.05, Haar で 1.004 倍)。
- universal threshold (4.39σ) は soft で過平滑化 (オラクルの 3.23 倍)。最適 τ は 1.4σ 程度。
- Haar が D4 より良い。局所的なエッジ・テクスチャが支配的な場ではサポートの広い基底は不利。

## 実験 E: スケール別エネルギー減衰

`E_lev ∝ 2^{e·lev}` の指数 e を測定。理論は滑らかな場で `e = 2p` (Haar 2, D4 4)、エッジ支配で `e = 1`。

| 場 | Haar | D4 |
| --- | --- | --- |
| smoothPeriodic (滑らか) | 1.96 | 3.91 |
| planeEdge (エッジ) | 1.03 | 0.98 |
| smooth | 1.99 | 2.13 |
| checker | 0.88 | 0.96 |
| scene | 0.68 | 0.84 |

解析場では係数数え上げの予測と定量一致 (滑らかな周期場: 1.96 / 3.91 ≈ 理論 2 / 4、エッジ: 1.03 / 0.98 ≈ 理論 1)。非周期の場ではトーラス境界の微分不連続のため D4 の指数が 3 程度まで落ちる (検証は `results/diagnostics.md`)。

## 実験 F: 4次元ライトフィールド

`L(s,t,u,v) = T(s + 0.5u, t + 0.5v)` (32×32×16×16) を Haar で 4 次元分解。エッジ支配の理論指数は `M^{-1/(d−1)}` から 4D で `−1/6 ≈ −0.167`。

- 4D せん断ライトフィールド: 測定 **−0.192** (2D 参照は −1.10)。次元が上がるとスパース性が急激に悪化する。
- diffuse ライトフィールド `L = g(s,t)` は **M=1024 で厳密に表現**できる。実効次元は 2。
- 視差 (せん断) が座標軸と整合しないことが本質的で、視差補償やせん断した基底の理論的根拠になる。

## 実験 G: Wavelet Integral Skipping

詳細ウェーブレットは積分で消える (`∫ψ = 0`) ため、積分推定では詳細係数を厳密に省略できる。消滅恒等式をランダムな詳細部分集合で数値検証 (最大偏差 2.8e-14) し、ブロック平均積分の分散が理論 `(1−ρ²)` どおり減ることを確認 (レベル 5 で 0.243 倍)。

## 実験 H: Wavelet Residual Rendering

8 フレームのパン映像で、前フレームのウェーブレット係数を再利用し、フレーム間残差の大きい係数だけを再計算した。同じ再計算数での独立レンダリングと比較:

- 遅い動き (0.005/frame): 10% の係数で誤差が独立レンダリングの 1/4.7 (Haar)。残差のスパース性が効く。
- 速い動き (0.02/frame): 小さい係数予算 (5%) では逆に 1.43 倍悪化。前フレームの係数を残すことが誤差になる。
- 予算を増やすと回復し、Haar は 20% で勝つ。有効性は「動き」と係数予算の比で決まる。
- recursive (前フレームの再構成基準) は anchored よりやや悪いが同傾向で、8 フレーム程度では誤差蓄積は限定的。

## 実験 I: Wavelet × Multigrid

周期 2D ポアソン方程式 (N=128、5 点差分、零平均部分空間) を相対残差 1e-8 まで解いた反復数:

| 手法 | 反復数 |
| --- | --- |
| Jacobi | 3000 回でも残差 3e-3 |
| CG | 95 |
| PCG (Haar 対角前処理) | 78 |
| PCG (D4 対角前処理) | 37 |
| MG V サイクル (双一次転送) | 12 |
| MG V サイクル (Haar 転送) | 14 |
| MGPCG | 7 |

D4 対角前処理は CG を 2.6 倍高速化し、消滅モーメントが多いほど有効という理論と整合。ウェーブレット転送の MG は標準の双一次とほぼ同等。前処理の重みは理論形 `2^{2j}` の推測ではなく厳密な対角計算が必要だった (推測では 835 反復に悪化)。

## 構成

```
src/
  wavelets.mjs   Haar / Daubechies-2 の直交フィルタバンク、2D DWT・逆変換、しきい値処理
  wavelets_nd.mjs 多次元 (4D ライトフィールド) の分離可能変換
  fields.mjs     合成放射輝度場 (scene / smooth / checker)
  metrics.mjs    MSE, PSNR, 相対 L2, log-log 傾き
  svgplot.mjs    依存なしの SVG 折れ線グラフ
  io.mjs         PGM 出力
  rng.mjs        再現可能な PRNG
experiments/
  expA_nonlinear_approximation.mjs
  expB_adaptive_sampling.mjs
  expC_control_variate.mjs
  expD_shrinkage.mjs
  expE_scale_decay.mjs
  expF_lightfield_4d.mjs
  expG_integral_skipping.mjs
  expH_residual_rendering.mjs
  expI_wavelet_multigrid.mjs
diagnostics/
  expB_decomposition.mjs   バイアス/分散分解と最適配分の比較
  expC_covariance.mjs      制御変量の誤差相殺の成分測定
  expE_asymptotics.mjs     D4 指数の要因分離 (境界 vs 漸近域)
test/
  wavelets.test.mjs   完全再構成とエネルギー保存の検証
docs/
  theory.md           数学的定式化と誤差評価
julia/                Julia 移植 (実験 A–C を再実装し、Node 実装と数値一致を検証)
run-all.mjs           全実験 → results/ を生成
run-diagnostics.mjs   検証診断 → results/diagnostics.md を生成
```

## 実行

```
node test/wavelets.test.mjs   # ウェーブレット核の検証
node run-all.mjs             # 全実験 + results/ の再生成 (約 10 秒)
node run-diagnostics.mjs     # 検証診断 + results/diagnostics.md の再生成
```

Julia 移植版 (要 Julia 1.6+):

```
julia julia/test/runtests.jl  # 核の検証
julia julia/run_all.jl        # 全実験 → julia/results/*.tsv
node julia/compare.mjs       # Node 実装との一致検証 (最大相対差 1e-13 程度)
```

必要環境: Node.js 18 以上。外部パッケージは使わない。

出力 (`results/`):

- `results.md` -- 実験結果のまとめ (自動生成)
- `expA.json`, `expB.json`, `expC.json` -- 生データ
- `figA_nonlinear_approximation.svg`, `figB_scene.svg`, `figB_smooth.svg`, `figC_control_variates.svg`
- `scene_ground_truth.pgm`, `scene_adaptive_N4096.pgm` -- 画像 (PGM ビューアで表示)

## 限界

- 2D の合成放射輝度場での評価であり、実際のパストレーシングの高次元積分ではない。
- 適応サンプリングのリスク推定はヒューリスティックで、分割と配分の同時最適化 (レート歪み最適化) は行っていない。
- 知覚的誤差、時間方向の再利用、デノイザとの組み合わせは評価していない。

理論的な背景と導出は [docs/theory.md](docs/theory.md) を参照。

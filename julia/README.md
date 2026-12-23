# Julia port

`wavelet-render-research` の実験 A–C を Julia に移植し、Node 実装と数値的に一致することを検証する。
外部パッケージは使わない (標準ライブラリすら不要で、`Random` も使わず自前の mulberry32 を実装)。

## 構成

```
julia/
  src/
    rng.jl        mulberry32 (src/rng.mjs とビット一致)
    metrics.jl    平均・母分散・log-log 傾き
    fields.jl     scene / smooth / checker の合成放射輝度場
    wavelets.jl   Haar / Daubechies-2 フィルタバンク、2D DWT・逆変換、しきい値処理
  experiments/
    expA.jl       非線形近似
    expB.jl       適応 Haar サンプリング
    expC.jl       多重解像度制御変量
  test/runtests.jl RNG の一致、完全再構成、エネルギー保存
  run_all.jl       全実験 → julia/results/*.tsv
  compare.mjs      Node の results/*.json と TSV を比較
```

## 実行

```powershell
julia julia/test/runtests.jl   # 核の検証
julia julia/run_all.jl         # 全実験 (~9 s)
node julia/compare.mjs        # Node 実装との一致検証
```

## 一致検証の結果

`node julia/compare.mjs` の出力 (最大相対差):

| グループ | 最大相対差 |
| --- | --- |
| A relError | 1.06e-13 |
| A slope | 6.53e-16 |
| B adaptive mean | 3.03e-16 |
| B adaptive std | 1.32e-14 |
| B uniform pixel | 1.87e-16 |
| B uniform best | 1.60e-16 |
| C rho2 | 3.68e-14 |
| C exact | 2.22e-15 |
| C estimated | 4.33e-15 |

許容差 1e-9 に対して十分小さく、差分は浮動小数点演算の丸め誤差の範囲。
B の `uniformBestLevel` のような離散的な選択も完全に一致している
(乱数列とサンプリング順序が同一のため、貪欲分割の意思決定も同じになる)。

## 移植メモ

- **RNG**: JS の `Math.imul` / `>>> 0` / `ToInt32` の意味論を `UInt32` のラップアラウンド演算で再現。
  `test/runtests.jl` で Node 側の期待値と 1e-15 以内で一致することを確認している。
- **2D 配列**: Node はフラット配列 + 行優先インデックス、Julia は `Matrix` (列優先) だが、
  各要素の演算順序は同じなので結果は一致する。
- **境界**: 周期境界 (トーラス) で両実装とも統一。
- **乱数の消費順**: サンプリング (x → y → 値) の順序を Node と同一にしている。

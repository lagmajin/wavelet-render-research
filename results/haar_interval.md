## Haar 区間和

再現はリポジトリ直下で `node diagnostics/haar_interval.mjs`。整数の累積和を参照とし、256以下は空区間を含む全区間、それ以上は決定的な標本。各サイズで境界例3件を重ねて確認。読出しは係数のみ。誤差は区間和の絶対誤差。

~~~
N queries maxReads symmetricReads fullReads maxAbsError
8 48 6 5 1 2.842e-14
32 564 10 9 1 5.684e-14
256 33156 16 15 1 1.705e-13
65536 65539 32 31 1 4.547e-13
~~~

## 複数区間の合計

`node diagnostics/haar_ranges.mjs`。N=8 の全2025区間対を累積和で照合。表は区間別と一括の係数読出し回数。tiles は等分割、stripes は [4i+1,4i+3)、single は [1,N−3)。

~~~
N pattern intervals separate joint
256 tiles 64 448 1
256 stripes 64 576 129
256 single 1 16 16
65536 tiles 64 448 1
65536 stripes 64 1088 137
65536 single 1 32 32
~~~

## 区間パターンの再利用
`node diagnostics/haar_reuse.mjs`。Xeon Platinum 8573C、Node v24.22.3。65536点、stripes 64区間。変換済み8入力を巡回し、個別、毎回集約、各系列で一度構築、構築済みの順に列を示す。実行順を巡回、1標本は16系列の平均、予熱3標本後9標本中央値。単位は系列全体の µs。変換と参照検算は含まない。

~~~
frames separate_us joint_us compile_apply_us cached_us
1 20.52 136.36 119.87 1.35
8 109.58 925.52 105.68 2.84
64 731.54 5619.06 121.95 21.04
~~~

## 移動区間の補正
`node diagnostics/haar_motion.mjs`。65536点、64区間、8信号。左右端を逆向きに1〜7点移動。Xeon Platinum 8573C、Node v24.22.3。各方式32評価の平均時間を順番巡回で計測、予熱3標本後9標本中央値。変換、基準計画の初期構築、変更一覧・現区間一覧の作成、累積和による検算は外。rebuild は現区間計画の再構築込み。correct は現在の信号での基準値計算込み。

~~~
moved separate_us rebuild_us correct_us
1 14.27 210.00 6.42
8 14.01 263.05 9.85
32 15.79 191.45 22.08
64 15.63 158.92 40.32
~~~

## 右へ平行移動したときの積分差
`node diagnostics/haar_translate.mjs`。32点で全非空区間と領域内の全非負整数移動を累積和と照合。表は左右の補正を別々に計算した場合と、4端点を同時処理した場合の係数読出し回数。

~~~
N start length shift separate grouped
256 1 6 1 18 5
256 1 6 3 20 8
256 1 6 9 20 7
256 124 6 1 18 15
256 124 6 3 19 16
256 124 6 9 25 17
65536 1 6 1 34 5
65536 1 6 3 36 8
65536 1 6 9 36 7
65536 32764 6 1 34 31
65536 32764 6 3 35 32
65536 32764 6 9 49 33
~~~

## 巡回原点を二つ持つ単位移動
`node diagnostics/haar_origins.mjs`。32点と256点は全点対、65536点は表の距離の全開始点で直接差と照合。列は点数、距離、単一原点の最大読出し数、二原点選択の最大、理論上界。距離が半周以下では上界達成も検証。

~~~
N distance baseline_max two_max bound
32 1 9 1 1
32 6 9 9 9
32 21 9 9 9
N distance baseline_max two_max bound
256 1 15 1 1
256 6 15 9 9
256 21 15 11 11
N distance baseline_max two_max bound
65536 1 31 1 1
65536 6 31 9 9
65536 21 31 11 11
65536 1000 31 23 23
~~~

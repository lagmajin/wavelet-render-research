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

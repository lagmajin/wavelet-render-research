# 理論ノート: ウェーブレットによるレンダリング計算量の削減

この文書はリポジトリ内の実験 A–C の数学的背景をまとめる。記号は 2 次元の画像平面
$\Omega = [0,1)^2$ を基本とし、必要に応じて高次元化する。

## 1. レンダリングは積分である

画素 $p$ の色は、放射輝度 $L$ と画素フィルタ $k_p$ の積分で与えられる:

$$
I_p = \int_\Omega L(x)\, k_p(x)\, dx .
$$

より一般にはパストレーシングのように、光輸送の積分を経路空間上で評価する:

$$
I = \int_{\mathcal{P}} f(\bar{x})\, d\mu(\bar{x}), \qquad
\hat{I}_N = \frac{1}{N}\sum_{i=1}^N \frac{f(\bar{x}_i)}{q(\bar{x}_i)},
\quad \bar{x}_i \sim q .
$$

計算量 = 被積分関数 $f$ の評価回数 $N$。したがって削減のレバーは 3 つに整理できる:

1. **表現**: $f$ をスパースな基底で表し、有意な係数だけを扱う (近似誤差の削減)。
2. **配分**: 有限のサンプルをどこに割り当てるか (分散の削減)。
3. **分散削減**: 安価な近似を使った制御変量・重点サンプリング。

実験 A が 1、実験 B が 2、実験 C が 3 に対応する。

## 2. 多重解像度解析 (MRA)

### 2.1 定義

$L^2(\mathbb{R}^d)$ の閉部分空間の列 $\{V_j\}_{j\in\mathbb{Z}}$ が MRA であるとは、

- $V_j \subset V_{j+1}$ (入れ子),
- $\bigcup_j V_j$ が $L^2$ で稠密、$\bigcap_j V_j = \{0\}$,
- $f \in V_j \iff f(2\,\cdot) \in V_{j+1}$,
- スケーリング関数 $\varphi$ が存在し $V_0 = \overline{\mathrm{span}}\{\varphi(\cdot - k)\}_{k\in\mathbb{Z}^d}$

を満たすこと。$W_j$ を $V_{j+1} = V_j \oplus W_j$ で定めると、ウェーブレット $\psi$ が $W_0$ を張る。
正規直交ウェーブレットでは

$$
f = \sum_k c_{j_0,k}\, \varphi_{j_0,k}
  + \sum_{j \ge j_0} \sum_k \sum_{\epsilon} d^{\epsilon}_{j,k}\, \psi^{\epsilon}_{j,k},
\qquad
c_{j,k} = \langle f, \varphi_{j,k}\rangle,\quad
d^{\epsilon}_{j,k} = \langle f, \psi^{\epsilon}_{j,k}\rangle .
$$

2 次元では分離可能基底 $\varphi\otimes\varphi$, $\varphi\otimes\psi$, $\psi\otimes\varphi$, $\psi\otimes\psi$ を使う
(LL, LH, HL, HH の 4 チャネル)。本リポジトリの `src/wavelets.mjs` は周期境界でこれを実装し、
完全再構成とエネルギー保存 (Parseval) をテストで確認している。

### 2.2 Haar と Daubechies

- **Haar**: $p=1$ 次 (消滅モーメント 1)。$\varphi = \mathbf{1}_{[0,1)}$, $\psi = \mathbf{1}_{[0,1/2)} - \mathbf{1}_{[1/2,1)}$。
  最も局所的だが粗い。
- **Daubechies-2 (D4)**: $p=2$ 次のコンパクトサポート直交ウェーブレット。4 タップのフィルタで、
  滑らかな部分に対して係数がより速く減衰する。

消滅モーメント $p$ は「多項式次数 $< p$ の成分を係数が感じない」ことを意味し、
滑らかな領域での係数減衰の速さを決める。

## 3. 非線形近似と誤差評価 (実験 A)

### 3.1 最良 M 項近似

$$
\sigma_M(f)_{L^2} = \inf_{\#\Lambda \le M} \Big\| f - \sum_{\lambda\in\Lambda} c_\lambda \psi_\lambda \Big\|_2 .
$$

係数を大きさの順に $M$ 個残すのが最良 (のオラクル) に近い。誤差は残した係数の二乗和:

$$
\sigma_M(f)^2 \approx \sum_{m > M} |c|_{(m)}^2 ,
$$

$|c|_{(m)}$ は $m$ 番目に大きい係数の絶対値。

### 3.2 係数の減衰からのヒューリスティック導出

2 次元 ($d=2$)、スケール $j$ の係数は $\sim 4^j$ 個、支持領域は $2^{-2j}$ 面積。

- **滑らかな領域**: $p$ 次ウェーブレットなら $|d_{j,k}| \lesssim C\, 2^{-j(p+1)}$
  (面積 $2^{-2j}$ × 振幅 $2^{j}$ × テイラー残差 $2^{-jp}$)。
  レベル $J$ まで全部残すと $M \sim 4^J$、誤差の二乗は
  $\sum_{j>J} 4^j \, 2^{-2j(p+1)} = \sum_{j>J} 4^{-jp} \sim 4^{-Jp} \sim M^{-p}$、すなわち

  $$
  \sigma_M \sim M^{-p/2} \quad \text{(滑らかな場)} .
  $$

- **ジャンプ不連続 (曲線状のエッジ)**: レベル $j$ で曲線を横切る係数は $\sim 2^j$ 個、
  大きさは $\sim J\,2^{-j}$ ($J$ はジャンプ幅)。$M \sim 2^J$、誤差の二乗は
  $\sum_{j>J} 2^j\, 2^{-2j} = \sum_{j>J} 2^{-j} \sim 2^{-J} \sim M^{-1}$、すなわち

  $$
  \sigma_M \sim M^{-1/2} \quad \text{(エッジ支配の場)} .
  $$

この 2 つが実験 A の読み方の基準になる:

| 場の性質 | 予測指数 | 実験 (Haar / D4) |
| --- | --- | --- |
| 滑らか | $-p/2$: Haar $-0.5$, D4 $-1$ | $-0.56$ / $-1.02$ |
| エッジ支配 | $-0.5$ (次数によらない) | scene $-0.80$ / $-0.86$, checker $-0.37$ / $-0.32$ |

レベル別の詳細エネルギー $E_j = \sum_{|k|=j} d_{j,k}^2$ で書くと、上の数え上げは

$$
E_j \propto 2^{-e j}, \qquad
e = 2p \ \text{(滑らか)}, \qquad e = 1 \ \text{(エッジ支配)}
$$

と整理できる ($M$ 項誤差は $E_j$ を細かいレベルから足し上げたもの)。実験 E はこの指数 $e$ を直接測定し、解析場 (周期境界で滑らかな場・波打つ半平面エッジ) で $e = 1.96$ / $3.91$ (Haar / D4, 理論 2 / 4) と $e = 1.03$ / $0.98$ (理論 1) を得ている。

注意: 指数は場が境界でも滑らかであることを前提にする。周期境界を持たないガウスをトーラス上で扱うと、境界で微分が不連続になり細スケールのエネルギーを支配して D4 の指数が 3 程度まで落ちる。これは診断 (`diagnostics/expE_asymptotics.mjs`) で確認できる。

scene がエッジと滑らかな領域の混合であるため中間的な指数になり、checker はいたるところ
不連続なので次数を上げても改善しない、という結果と整合する。

### 3.3 Besov 空間による定式化

上記のヒューリスティックは Besov 空間 $B^s_q(L^q)$ を使うと厳密化できる。
代表的な定理 (Cohen 1993; DeVore–Jawerth–Popov 1992) は、適切な正則性と $0 < s < q$ の下で

$$
\sigma_M(f)_{L^q} \lesssim M^{-s/d}\, \|f\|_{B^s_{q,\infty}} .
$$

$q=2$ なら指数は $-s/2$。ただしこの評価はクラスに対する一様評価であり、
特定の $f$ (例えば直線エッジ) には最良でないことがある。実用上は 3.2 の係数数え上げの
方が鋭い予測を与える。要点は「指数は場の特異性の構造に依存し、ウェーブレットの次数は
滑らかな部分にしか効かない」こと。

## 4. 雑音つき係数の推定としきい値

レンダリングでは係数 $c_\lambda = \int f\, \psi_\lambda$ をモンテカルロで推定する:

$$
\hat{c}_\lambda = \frac{1}{n_\lambda}\sum_{i=1}^{n_\lambda} \frac{f(x_i)\,\psi_\lambda(x_i)}{q_\lambda(x_i)},
\qquad \mathrm{Var}(\hat{c}_\lambda) = \frac{\sigma_\lambda^2}{n_\lambda} .
$$

重点サンプリング $q_\lambda \propto |\psi_\lambda|$ を使うと重みが有界になり分散が小さい。
係数を推定誤差込みで扱うと、二乗誤差の期待値は近似誤差と推定誤差に分解される:

$$
\mathbb{E}\|f - \hat f\|_2^2
\;\approx\; \sum_{\lambda \notin \Lambda} c_\lambda^2
\;+\; \sum_{\lambda \in \Lambda} \frac{\sigma_\lambda^2}{n_\lambda} .
$$

しきい値 $\tau$ で「統計的に有意な係数だけ残す」と、$|c_\lambda| \lesssim \tau$ の係数は
落とされるがその真値は高々 $\tau$ 程度なので損は小さい。古典的な universal threshold は
$\tau = \sigma\sqrt{2\log P}$ ($P$ は係数の総数) で、白色雑音の最大振幅を抑える
(Donoho–Johnstone 1994)。

$\tau$ を真値を知らずに選ぶ方法として Stein の不偏リスク推定 (SURE) がある。
ソフトしきい値 $\eta_\tau(y) = \mathrm{sign}(y)\max(|y|-\tau, 0)$ に対して

$$
\mathrm{SURE}(\tau)
= P\sigma^2 - 2\sigma^2\,\#\{\lambda : |y_\lambda| \le \tau\}
+ \sum_\lambda \min(y_\lambda^2, \tau^2)
$$

がリスクの不偏推定量になる。実験 D では SURE がオラクルとほぼ一致し
(σ=0.05, Haar で 1.004 倍)、universal threshold は最適の 3 倍以上の MSE になる
(最適 $\tau \approx 1.4\sigma \ll 4.39\sigma$) ことを確認した。
これは「理論しきい値は最悪ケース保証であって、有限 P では大きすぎる」という
典型的な結果である。

実験 A は雑音なしで近似誤差だけを見ており、実験 B・C が推定誤差の側を扱う。

## 5. 適応分割とサンプル配分 (実験 B)

### 5.1 リスクの分解

画像をリーフからなる分割 $\mathcal{P}$ で区切り、リーフ $b$ の面積 $A_b$、
サンプル数 $n_b$、平均 $\bar f_b$ で再構成すると

$$
\mathbb{E}\|f - \hat f_{\mathcal P}\|_2^2
= \sum_{b} A_b \frac{\sigma_b^2}{n_b}
+ \sum_b A_b \Delta_b^2 ,
\qquad \Delta_b^2 = \mathrm{Var}\big(f \mid b\big) .
$$

第 1 項は分散、第 2 項はブロック内の未解像成分による二乗バイアス。
これは Haar の詳細係数のエネルギー $\Delta_b^2$ がそのままリスクに出てくる形で、
「有意な詳細係数のブロックを分割する」ことがバイアス項を減らすことを意味する。

### 5.2 分散最適配分

$\sum_b n_b = N$ の下で第 1 項を最小化すると (Lagrange 乗数法)

$$
n_b \propto \sqrt{A_b\, \sigma_b^2}
\;\;\Rightarrow\;\;
\sum_b A_b \frac{\sigma_b^2}{n_b} = \frac{\Big(\sum_b \sqrt{A_b \sigma_b^2}\Big)^2}{N} .
$$

本実装は分割終了後にこの配分で残予算を使う。

### 5.3 分割の基準と限界

実装は $A_b \Delta_b^2$ が最大のリーフを分割する貪欲法。分割でサンプルは捨てず、
子リーフに引き継ぐ。理論的な最適性は保証されない (レート歪み最適化は未実装) が、
重要な定性的帰結がある:

- 滑らかな場では $\Delta_b^2 \sim |\nabla f|^2 A_b$ なので、バイアス項は $O(A_b)$ で
  分割とともに速く減る。一方、等しい $\sigma$ の下では分散項の最適値はブロック数に
  よらず $\sigma^2/N$ 程度。したがって**薄く広く細かい格子でサンプルする**のが最適になり、
  少数のブロックにサンプルを集中させる適応法は不利になりうる (n≥2 の分散推定が必要な
  こともあり、実験 B の smooth 場で実際に負けている)。
- エッジ支配の場では大きな $\Delta_b^2$ を持つリーフが曲線状にしかないので、
  適応法はそこに予算を集中できる (scene で勝つ)。
- 診断 (`diagnostics/expB_decomposition.mjs`) では、最終分割上の最適配分と比べても
  MSE がほぼ変わらない、すなわち配分はほぼ最適で、残る差は分割の粗さ (バイアス) に
  由来することを確認している。smooth 場では適応分割のバイアスが一様格子の約 7 倍で、
  これが負けの原因。

## 6. 制御変量 (実験 C)

### 6.1 標準的な制御変量

$g$ を安価な近似、$\mu_g = \mathbb{E}[g]$ を既知として

$$
\hat\mu = \bar f_N - \beta\,(\bar g_N - \mu_g),
\qquad
\mathrm{Var}(\hat\mu) = \mathrm{Var}(f - \beta g)/N .
$$

最適 $\beta = \mathrm{Cov}(f,g)/\mathrm{Var}(g)$ で最小分散は $(1-\rho^2)\,\mathrm{Var}(f)/N$。

### 6.2 ウェーブレット射影の場合

$g = P_j f$ (レベル $j$ の Haar 射影) は直交射影なので

$$
\mathrm{Var}(f) = \mathrm{Var}(g) + \mathrm{Var}(f-g),
\qquad \rho^2 = \frac{\mathrm{Var}(g)}{\mathrm{Var}(f)} = \frac{\|P_j f\|_2^2}{\|f\|_2^2}.
$$

$g$ の平均は $\mu_g = \int g = \sum_b A_b \mu_b$ で、ブロック平均から直接計算できる。
実験 C の "exact control" はこの場合で、理論比 $(1-\rho^2)$ を数値で確認している
(公平のため、一様 MC のサンプル数が多い分 $(N_0+N)/N$ を掛けて比較)。

### 6.3 平均をサンプルから推定する場合

実際には $\mu_g$ もサンプルから推定する: $\hat\mu_g = \sum_b A_b \bar f_b$。
推定量 $\hat\mu = \hat\mu_g + \overline{(f - \hat g)}_N$ は不偏である
($\mathbb{E}[\hat\mu_g] = \mu_g$)。素朴には「粗い平均の推定コストが無駄」に見えるが、
同じブロック平均 $\bar f_b$ が 2 つの項に逆符号で入るため、推定誤差が相殺される:

$$
\hat\mu = \bar f_{N} + \big(\hat\mu_g - \bar{\hat g}_{N}\big).
$$

補正項は「2 つの独立な $\mu_g$ 推定値の差」で、その分散は小さい。実際、診断
(`diagnostics/expC_covariance.mjs`) で成分を測ると
$\mathrm{Cov}(\hat\mu_g, \text{残差}) / \mathrm{Var}(\hat\mu_g) \approx -1$ が
全レベルで成り立ち、推定誤差がほぼ完全に相殺されることを確認できる。
実験 C ではこれが中程度のレベル ($j \le 4$) で exact control に近い分散削減
(約 0.5) を与えるが、$j=5$ のようにブロックあたりのサンプルが 1 個になると
相殺が不完全になり劣化する。

## 7. 高次元への拡張と限界

- レンダリングの積分は 2D 画像平面にとどまらない: 半球上の入射輝度、ライトフィールド、
  経路空間 (数十次元)。ウェーブレットの指数 $-s/d$ は次元 $d$ とともに悪化する。
  高次元ではスパース性だけに頼れず、重点サンプリングや階層構造との組合せが必須。
- 次元の効果はエッジ支配の場で定量的に書ける。不連続面は $d-1$ 次元、レベル $j$ で
  それを横切る係数は $\sim 2^{j(d-1)}$ 個、各係数の大きさは $\sim 2^{-jd/2}$ なので

  $$
  \text{error}^2 \sim M^{-1/(d-1)}
  \;\;\Longrightarrow\;\;
  \text{error} \sim M^{-1/(2(d-1))},
  $$

  すなわち $d=2$ で $M^{-1/2}$、$d=4$ で $M^{-1/6}$。実験 F の 4D せん断ライトフィールドは
  指数 $-0.192$ で、理論値 $-1/6 \approx -0.167$ に近い。
- ただし指数を決めるのは名目次元ではなく**実効次元**である。視点に依存しない
  diffuse ライトフィールド $L = g(s,t)$ は実効次元が 2 で、実験 F では $M=1024$ で
  厳密に表現できた。視差 (せん断) は実効次元を 4 に押し上げる典型的な構造で、
  せん断に沿った基底・視差補償・階層的な視差分割が理論的に動機づけられる。
- 本リポジトリは 2D の合成放射輝度場と小さな合成ライトフィールドで「表現・配分・分散削減」
  の基本的な振る舞いを切り出して調べる最小構成であり、実際の光輸送の高次元性は扱っていない。
- 画像平面のウェーブレットは、被写界深度・モーションブラー・グロッシー反射のような
  「レンズ/角度的な」次元とは別に考える必要がある。

## 8. 記号表

| 記号 | 意味 |
| --- | --- |
| $V_j, W_j$ | MRA の近似空間と詳細空間 |
| $\varphi, \psi$ | スケーリング関数、ウェーブレット |
| $c_{j,k}, d_{j,k}$ | 近似係数、詳細係数 |
| $p$ | 消滅モーメント数 (Haar 1, D4 2) |
| $\sigma_M(f)$ | 最良 M 項近似誤差 |
| $s$ | Besov 正則性指数 |
| $\Delta_b^2$ | ブロック $b$ 内の分散 (バイアス項) |
| $\rho^2$ | 制御変量が説明する分散の割合 |

## 9. 代表的な文献

- S. Mallat, *A Wavelet Tour of Signal Processing*, 3rd ed., Academic Press, 2009.
- I. Daubechies, *Ten Lectures on Wavelets*, SIAM, 1992.
- R. DeVore, B. Jawerth, V. Popov, "Compression of wavelet decompositions", *SIAM J. Math. Anal.*, 1992.
- D. Donoho, I. Johnstone, "Ideal spatial adaptation by wavelet shrinkage", *Biometrika*, 1994.
- C. Stein, "Estimation of the mean of a multivariate normal distribution", *Annals of Statistics*, 1981.
- D. Donoho, "Wedgelets: nearly minimax estimation of edges", *Annals of Statistics*, 1999.
- P. Hanrahan, D. Salzman, L. Aupperle, "A rapid hierarchical radiance method for unstructured environments", SIGGRAPH 1991.
- S. Gortler, P. Schröder, M. Cohen, P. Hanrahan, "Wavelet radiosity", SIGGRAPH 1993.
- M. Levoy, P. Hanrahan, "Light field rendering", SIGGRAPH 1996.
- R. Ramamoorthi, P. Hanrahan, "Frequency space environment map rendering", SIGGRAPH 2002.
- J. Krivanek, P. Gautron, S. Pattanaik, K. Bouatouch, "Radiance caching for efficient global illumination computation", *IEEE TVCG*, 2005.

## Wavelet Integral Skipping — 箱型重みの厳密な区間和

N=2^m の離散列の直交 Haar 変換を保持する。半開区間 [l,r) の和への DC 寄与は (r−l)dc/√N。幅 w の詳細基底は支持区間の左半分で +1/√w、右半分で −1/√w。従って先頭から端点 t までの和には t が内部にある基底だけが寄与し、その重みは u=t mod w として min(u,w−u)/√w となる。右端と左端でこの原始関数を引き算する。同じ支持なら重みを先に引き、ゼロなら係数を読まない。

各段で最大2個、根は最大1個なので DC 込みで 2m 個以下（m≥1）。m≥3 では [1,N−3) が達成する。両端が奇数で根以外は別の支持に入り、根での重みも異なる。[1,N−1) は根が相殺する。非整数境界や区間内部で変動する重みは対象外。

### 複数区間の総和と係数の相殺
整数端点に左端 −1、右端 +1 を加算する。各端点の符号和を前節の三角形の重みに掛け、同じ段・同じ支持ごとに合算すれば、線形性により区間和の総和になる。重複は重複回数だけ数える。DC は延べ長さで重み付けする。各詳細係数の合算重みが非零なら、少なくとも一つの区間で非零だったため、個別に求める場合の読出し回数を超えない。整数重みが安全に表現できる範囲を仮定する。実数上、非零重みの係数を一つでも読まないと、その係数だけ異なる二入力を区別できない（任意の変換済み入力、補助情報なし）。

### 変換済み信号を差し替える場合
区間和の重みは支持と端点のみに依存する。同じ長さ・同じ基底・同じ区間なら非零の段、添字、重みを記録し、信号ごとに内積のみ評価できる。非零詳細数 D に対し追加記憶 O(D+1)、F 回の適用費 O(F(D+1))。構築費 B、個別計算時間 U、適用時間 V の一定費模型で B+FV < FU が成立するには U>V かつ F>B/(U−V) が必要十分（B≥0）。

### 端点が動く場合の補正
現在の信号の累積和を P、符号付き区間和を F(a,b)=P(b)−P(a) と置く。基準 [a,b) が [l,r) に変わると F(l,r)−F(a,b)=F(b,r)−F(a,l)。変換済みの現在の信号に対して基準パターンの内積を一度計算し、変更した各区間につき最大2回の区間和で補正できる。変更一覧に各変更を一度だけ含める。基準の非零詳細数 D、変更数 M で O(1+D+M log N)。信号自体の時間変化に制約はない。

### 等幅区間の平行移動で消える上位係数
同じ信号で [a,b) を h≥0 だけ右へ動かす。差は P(a)−P(b)−P(a+h)+P(b+h)。長さが同じなので DC は消え、各段で同じ支持の三角形重みを先に合算できる。特に [a,b+h) を含む最小の整列二進ブロックの幅を 2^d とすると、それより上の各 Haar 基底はこのブロック内で一定。差の総重みは0なので読出し不要。各段で端点は4個、最上段は1支持で、d≥1 なら詳細の読出しは高々 4(d−1)+1 回。

近さだけでは d は制限できない。N=2^m≥16、a=N/2−4、b=N/2+2、h=1 では差は x[b]−x[a]。根以外の全段で異なる支持が2個、根では左右の符号が逆なので1個が必要。合計 2m−1 個。任意の実数信号、補助情報なしではこれらの非零重みの係数を独立に変えられるため下界でもある。

### 二つの原点で単位移動の最悪読出しを抑える
N=2^m、0≤a<b<N、g=b−a。区間 [a,b) を1点右へ動かす差 x[b]−x[a] を求める。原点0と s=round(N/3) の巡回 Haar 変換を保持し、片方を選んで使う。最小共通二進ブロック幅が 2^d なら、下の d−1 段で各2個、共通段で1個、上では0個の詳細を読む。d は原点からの二添字の XOR のビット長。任意の信号で選択した変換だけを使うとき全ての非零重みが必要。

幅 w≥2 の二進格子で両原点の境界の最短距離は round(w/3)。3s=N±1 より 3s≡±1 (mod w) であり、s mod w は round(w/3) かその補数になる。幅 w<N の両格子がともに二点を分離するには (a,b] に両方の境界が必要で、g≥round(w/3)+1。従って

    D = min(m, ceil(log₂(3g−1)))

とすると幅 2^D で少なくとも一方は二点を含む（全幅なら自明）。読出しは最大 2D−1。

g≤N/2 ならこの最悪値は鋭い。D=1 は自明。u=2^(D−1) とすると g>round(u/3)。g≥u なら円周上の短い方の距離も u 以上で幅 u に収まらない。g<u なら標準境界 u と最寄りの他方の境界を両方またぐよう b を二境界の大きい方、a=b−g とする。0≤a<b<N で両格子の幅 u に収まらない。この下界は二変換の係数を混合する方式には主張しない。

# Delay–Rate 平面の雑音統計

`--noise-stat` は、同じ積分区間の複素Delay–Rate平面から集計対象を段階的に絞り、
ピーク付近や高振幅セルが雑音の推定にどれだけ影響するかを調べる。
`off` は同じ平面でピークの行・列から離れたセルを指す。別途取得したOFF天体の観測は使わない。
`clean` にも弱い信号や干渉が残り得る。これらの選別で通常のフリンジSNRを再計算することはない。

## SIGMAGEMの例（28,800秒）

| 比較 | 残るセル数 | 何を調べるか |
|---|---:|---|
| `all` | 29,491,200 | 28,800行 × 1,024列の全体を基準にする |
| `all → off` | 29,461,377 | ピークを通る1行と1列、計28,800 + 1,024 − 1 = 29,823セルの影響を見る |
| `off → clean` | 29,440,623 | 振幅が約8.3225 × 10⁻⁷を超えた20,754セルの影響を見る |

しきい値は `off` の `sigma_median`（1.6644990 × 10⁻⁷）の5倍。
この例では `off` の約0.0704%がしきい値を超えた。理想的なレイリー分布で真の尺度の5倍を超える割合は
exp(−25/2) ≈ 0.000373%（このセル数なら約110セル相当）。これは比較の目安で、原因の特定や有意性の判定には使えない。

**6枚のPNGはそれぞれ3標本と理論分布を比較する。** `_amp_tail.png` の横軸5で、上記の超過割合に対応する青い破線と
理論値の赤線を比較できる（図は境界値を含む）。超過確率が0になると対数が定義できないため、`clean` の緑の点は5σを超えると途切れる。
3標本を比較するにはTSVの各行か、NPZの `amp_counts[0]`、`amp_counts[1]`、`amp_counts[2]` を使う。

## 実行方法と出力

```sh
frinZ --in scan.cor --noise-stat > summary.tsv
frinZ --in scan.cor --length 60 --loop 2 --noise-stat > intervals.tsv
awk -F '\t' 'NR==1 || $3=="off"' intervals.tsv
```

標準出力はヘッダー付きの要約TSV。出力先は標準エラーに表示する。
入力ファイルの親ディレクトリの `frinZ/noise/stat/` に、開始セクター、積分点数、探索モードごとに次の4種類（計9ファイル）を保存する。
同じ名前で再実行すると上書きする。追加の `--npz` 指定は不要。

| 拡張子 | 内容 |
|---|---|
| .npy | 解析用の複素平面。complex64、軸順は [rate, delay] |
| .npz | 座標、選別結果、統計量、ヒストグラム、局所RMS |
| .tsv | 1区間につき3行の全統計量と観測情報 |
| .png | 実測分布と理論曲線を比較する個別の図6枚（各1600×1000 px） |

| PNGの凡例 | 表示 | 対象 |
|---|---|---|
| All cells | 灰色の実線 | all |
| Excluding fringe axes | 青い破線 | off |
| 5-sigma clipped | 緑の点 | clean |
| Ideal noise | 赤い実線 | 理想的な円対称複素ガウス雑音のモデル |

3標本でビン境界と規格化のσを共有し、各標本の有効セル数を分母に使う。空の標本は描画しない。
振幅（`_amp.png`）、超過確率の常用対数（`_amp_tail.png`）、パワー（`_power.png`）、
実部（`_re.png`）、虚部（`_im.png`）、位相（`_phase.png`）を出力する。超過確率には表示範囲を超えた高振幅セルも含める。
規格化には off の sigma_median を使い、正の有限値が得られなければ all の sigma_median、sigma_mle、1 の順で代用する。
`--rfi hist` の出力先は従来どおり `frinZ/rfi/`。

振幅は比率で、通常表示の % に直すには100倍する。集計は倍精度。
解析用平面のサイズは `n_rate` と `n_delay` で確認する。描画用のパディングは含まない。

## 集計対象

| set | cell_class | 対象 |
|---|---|---|
| all | ≥1 | 有限な全セル |
| off | ≥2 | 選択ピークのdelay列、rate行（複数行の場合）、マスク領域、RFI処理時のゼロ値を除外 |
| clean | 3 | off のうち振幅が off の sigma_median の5倍を超えるセルを一度だけ除外 |

非有限値は0。しきい値を決められない場合や中央値が0の場合はクリップしない。
対象が空の場合や分散の自由度が足りない場合、該当する統計量は NaN となる。
clean は裾を切った標本なので、分布の裾の検証には off も使う。残存信号や干渉も含み得る。

## 数値の読み方

実部・虚部が独立で同じ分散の平均ゼロ正規分布なら、各セルの振幅 R = |Z| はレイリー分布に従う。
区間の振幅RMSは複数セルの集計値。セル間の相関があると、セル数をそのまま独立標本数にはできない。

- `var_re`、`var_im`、`amp_var` は分母 n−1 の標本分散。`sigma_iq` は実部と虚部の標本分散の平均の平方根。
- `amp_rms` = √mean(R²)。レイリー分布の尺度推定値は `sigma_mle` = amp_rms / √2、`sigma_median` = median(R) / √(2 ln 2)、`sigma_mean` = mean(R) √(2/π)。
- `sigma_mad_re` と `sigma_mad_im` は各成分の中央絶対偏差の約1.4826倍。
- `mean_abs_dev` は mean(|Z − mean(Z)|)。`noise_frinz` と `snr_frinz` は元の解析結果で、3行に同じ値を記録する。

## NumPyでの読み出し

```python
from pathlib import Path
import numpy as np

for path in sorted(Path("frinZ/noise/stat").glob("*.npz")):
    z = np.load(path.with_suffix(".npy"), mmap_mode="r")
    with np.load(path) as a:
        print(path, z.shape, a["sets"].tobytes().decode())
        off = z[a["cell_class"] >= 2].astype(np.complex128)
        print(np.sqrt(np.mean(np.abs(off)**2) / 2), a["sigma_mle"][1])
        edges, counts = a["amp_edges"], a["amp_counts"][1]
```

座標は `rate_hz` と `delay_sample`。統計量と度数の先頭軸は all, off, clean の順。
`re`、`im`、`amp`、`power`、`phase_rad` にそれぞれ `_edges` と `_counts` がある。
通常の128ビンに下限未満と上限以上を加えた130ビン。位相は振幅ゼロを除く。
`block_rms` は clean の32×32セルごとの振幅RMSで、端の部分ブロックも含む。空ブロックは NaN。

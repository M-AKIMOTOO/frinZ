# グラフの保存と速度試験

## 保存方法

標準設定の `frinZ` は描画したRGB画像を可逆圧縮して一度だけ保存する。PNGの再読み込み、減色と再保存を省く。ヒートマップでは列と行の対応を先に計算し、同じセルを示す画素の色を再利用する。RFIの境界線は各画素の位置で判定する。独立した図は描画用の最大3スレッドを共有する。大きなイメージング画像はメモリ使用量を抑えるため順番に描く。

旧版と同じPNG圧縮処理を使うには、環境変数 `FRINZ_PNG_MODE=legacy` を指定する。旧版で減色していた図は、フォントに加えて `pngquant` の有無・バージョンにも依存する。標準設定ではPNGファイルのSHA-256が変わり、減色後の画像と色が異なる場合がある。下の80枚の合計容量は7,132,891バイトから16,436,643バイトになった。

`frinZtable` は表の時刻形式と参照日をグラフ単位で判定し、MJD軸と時間軸のPNGを並行して保存する。PDFとEPSの生成スクリプトは各系列の誤差棒をまとめて描く。`pulsar_gating` は位相図の振幅配列の複製を省き、チャネルごとに描画処理を開始していた箇所を位相ビン単位にまとめた。Python補助ツールのPNGには可逆圧縮レベル1を使用する。`tools/frinZinband.py` は `--pngquant` で明示的に減色できる。

## 計測結果

描画変更の直前と直後の作業ツリーから、同じ環境で `frinZ` をリリースビルドした。Intel Core i7-12700H、Rust 1.94.0、pngquant 3.0.3、`RAYON_NUM_THREADS=4` を使用。入力を一時ディレクトリに複製し、旧版と新版の実行順を交互に入れ替えて各5回計測した。25条件のうち、長い生データの試験にはJ0953+0755の観測ファイルを使用した。数値は起動・解析・描画・ファイル保存を含むCLI全体の時間の中央値。入力の複製とハッシュ計算の時間は除外した。

| 実行条件 | PNG数 | 変更前 (ms) | 変更後 (ms) | 速度比 |
|---|---:|---:|---:|---:|
| `--plot` | 1 | 181.48 | 39.15 | 4.64倍 |
| `--plot --frequency` | 1 | 184.33 | 34.60 | 5.33倍 |
| `--plot --loop 5 --length 32` | 5 | 787.25 | 91.49 | 8.60倍 |
| `--dynamic-spectrum` | 2 | 158.11 | 33.80 | 4.68倍 |
| `--raw-visibility` | 2 | 139.57 | 35.97 | 3.88倍 |
| `--rfi histogram count:2 bins:64` | 8 | 872.78 | 116.59 | 7.49倍 |
| `--spectrum` | 1 | 101.08 | 33.24 | 3.04倍 |
| `--add-plot --loop 5` | 7 | 140.02 | 36.57 | 3.83倍 |
| `--bandpass-table` | 1 | 101.03 | 27.92 | 3.62倍 |
| `--allan-deviance --loop 5` | 1 | 54.53 | 25.59 | 2.13倍 |
| `--wwz --loop 15` | 6 | 453.02 | 61.24 | 7.40倍 |
| `--uv 1` | 1 | 29.05 | 29.18 | 1.00倍 |
| `--maser off:linear band:10-100` | 4 | 340.19 | 41.43 | 8.21倍 |
| `--folding period:4` | 1 | 99.48 | 28.81 | 3.45倍 |
| `--uptimeplot` | 1 | 93.03 | 29.17 | 3.19倍 |
| `--imaging` | 2 | 49.49 | 41.60 | 1.19倍 |
| `--fringe-rate-map` | 4 | 375.19 | 180.16 | 2.08倍 |
| `--cumulate 2` | 8 | 316.80 | 168.25 | 1.88倍 |
| `--in-beam` | 8 | 297.06 | 74.20 | 4.00倍 |
| `--search acel --loop 5` | 3 | 166.45 | 33.20 | 5.01倍 |
| `--plot --drange -4 4 --rrange -0.1 0.1 --mask 1 2 0 0.1` | 1 | 174.23 | 37.40 | 4.66倍 |
| `--raw-visibility --length 4096` | 2 | 295.21 | 57.42 | 5.14倍 |
| `--spike34` | 8 | 756.94 | 155.51 | 4.87倍 |
| `--multi-sideband` | 1 | 50.16 | 42.97 | 1.17倍 |
| `--phase-reference hybrid` | 1 | 66.48 | 32.81 | 2.03倍 |
| **中央値の合計** | **80** | **6282.95** | **1488.30** | **4.22倍** |

UV図は以前から減色処理がなく、5回の測定ではほぼ同じ時間だった。別途41回ずつ実行した中央値は28.79 msと27.94 msで、差は小さい。実行時間は観測データ、CPU負荷、フォント環境、圧縮ツール等によって変わる。全引数の組み合わせや対話型GUIのフレームレートは未計測。

## 互換性と再実行

[計測値とSHA-256](frinz-plot-sha256.json)には使用した実行ファイル、入力、引数、各回の時間と画像ごとの検査値を保存した。`ms` と `bytes` は旧版、新版の順。`rgb_sha256` は幅、高さ、左上から行順に並べた8ビットRGBのSHA-256。比較専用の旧版実行では、一時ディレクトリのラッパーで `pngquant` に渡す直前の画像を保存し、本来の圧縮処理も実行する。計測時にはラッパーを使わない。80枚すべてで寸法と減色前のRGBのSHA-256が一致した。

互換モードでは[CLI回帰試験](frinz-compatibility.md)の95条件で、終了状態、標準出力、標準エラー、生成ファイル198個が一致した。標準モードでも同じ95条件でPNG以外の135ファイルと終了状態・標準出力・標準エラーが一致した。別途、開発用ビルドで `frinZtable` の3種類と `pulsar_gating` の9枚のRGB画素を旧版の減色前と比較し、すべて一致した。画像の再現性だけでは観測値の物理的な正しさは判定できない。

リポジトリ直下でPython 3.11以降、Pillow、参照用の `cor/` と変更前の実行ファイルを用意する。入力ファイル名は記録の `input_sha256` にある。

```sh
cargo build --locked --release -p frinZ --no-default-features --bin frinZ
python3 tools/benchmark_frinz_plots.py /path/to/old/frinZ target/release/frinZ target/plots.json --runs 5
python3 tools/benchmark_frinz_plots.py /path/to/old/frinZ target/release/frinZ target/uv.json --case uv --runs 41
FRINZ_PNG_MODE=legacy python3 tools/check_frinz_cli.py /path/to/old/frinZ target/release/frinZ target/cli-legacy.json
cargo test --locked --workspace
```

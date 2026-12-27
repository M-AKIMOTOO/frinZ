<img src="./src/frinZmain/logo1.png" width=45%>  <img src="./src/frinZmain/logo2.png" width=45%>

# frinZ

Rust version of frinZ.py - A high-performance fringe-fitting tool for VLBI data analysis.  
Original Python version: https://github.com/M-AKIMOTOO/frinZ.py

## Overview

frinZ is a Rust implementation of the frinZ fringe-fitting tool for processing Very Long Baseline Interferometry (VLBI) correlation data. It provides accurate delay and rate measurements with enhanced performance compared to the original Python version.

## Features

- **Fringe fitting analysis** for VLBI correlation data (.cor files)
- **Phase reference calibration** with polynomial fitting
- **Precise search mode** with iterative refinement
- **RFI mitigation** with frequency range exclusion
- **Bandpass calibration** with compressed NPZ support
- **Visualization** with delay/rate plots and cumulative SNR plots
- **Multiple output formats** (text, compressed NPZ, plots)
- **Cross-power spectrum analysis**
- **Pulsar gating analysis** with dedispersion, folding, and gating reports

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/M-AKIMOTOO/frinZ.git
cd frinZ

# Install to ~/.cargo/bin
cargo install --locked --path . --bin frinZ
```

### Development Build

```bash
# Check only the publishable frinZ crate
cargo check -p frinZ --all-targets

# Build the frinZ binary
cargo build -p frinZ --bin frinZ --release

# Build everything in this repository
cargo build --workspace --release
```

### Local Tools In This Workspace

This repository is split into:

- `frinZ`: publishable crate with the `frinZ` and `frinZtable` binaries
- `frinZ-tools`: local-only package for `gfrinZ`, `pulsar_gating`, `cormerge`, and `bandscythe`

```bash
# Check all local tools
cargo check -p frinZ-tools --all-targets

# Build all local tools
cargo build -p frinZ-tools

# Build each tool separately
cargo build -p frinZ-tools --bin gfrinZ --release
cargo build -p frinZ-tools --bin pulsar_gating --release
cargo build -p frinZ-tools --bin cormerge --release
cargo build -p frinZ-tools --bin bandscythe --release
```

Run examples:

```bash
cargo run -p frinZ-tools --bin gfrinZ --release -- --help
cargo run -p frinZ-tools --bin pulsar_gating --release -- --help
cargo run -p frinZ-tools --bin cormerge --release -- --help
cargo run -p frinZ-tools --bin bandscythe --release -- --help
```

**Note:** crates.io publish target is `frinZ` only. On Windows, antivirus software may flag the compiled binary.

### frinZtable: 解析結果の表・統計・グラフGUI

`src/frinZtable/` は frinZ の TSV 出力を表計算形式で扱うネイティブGUIです。ルートの `frinZ` パッケージに登録し、`table-gui` 機能を既定で有効にしています。通常のインストールでは機能フラグの指定は不要です。

```bash
cargo build -p frinZ --bin frinZtable
./target/debug/frinZtable '/home/akimoto/collaboration_共同研究/XRISM/4U1755-338/YI/I26283X/i26283x_frinZ_len0s_c_time.tsv'

# インストールする場合
cargo install --locked --bin frinZtable --path .
# Linuxのアプリ一覧・TSVの「別のアプリケーションで開く」に登録
frinZtable --install-desktop

# GUI依存関係を含めず、解析CLIだけをビルドする場合
cargo build -p frinZ --no-default-features --bin frinZ
```

- `#` 行はデータに含めません。コメント形式の列名・単位はメタデータとして読み取り、その他のコメントは保存・再出力します。ヘッダーのない21列TSVでは `frinZmain/output.rs` のヘッダー生成関数から列名・単位を取得します。AmpとNoise-levelはすでに%であり、さらに100倍しません。周波数モードはヘッダーまたは `_freq` を含むファイル名で判別し、それ以外のヘッダーなしファイルには `--frequency` を指定できます。
- 列見出しをクリックすると数値・日時・文字列を昇順／降順にソートします。天体別のソート、天体フィルター、全セル検索、数値範囲フィルターにも対応します。
- 背景は黒、文字・軸・プロットは白です。`Source` のチェックボックスで複数天体を同時に選択できます。天体の区別にはマーカー形状を使い、ヒストグラムでは線種も変えます。
- セルを選択して上部の入力欄で編集し、`Apply` または Enter で確定します。ダブルクリック／F2で入力欄に移動し、Shiftクリックで矩形範囲を選択、Ctrl+C／Ctrl+VでTSV形式のコピー・貼り付け、Ctrl+Z／Ctrl+Yで最大50操作の取り消し・やり直しができます。計算列は読み取り専用です。
- 表示中の行または選択した行について、列ごとの件数・欠損数・合計・平均・中央値・標本標準偏差・標準誤差・最小値・最大値・RMSを計算します。非数値・NaN・無限大は除外します。標準偏差はn−1で計算し、1件では標準偏差・標準誤差を未定義として表示します。Phaseの統計は通常の算術統計であり、±180°の折り返しを補正しません。
- 天体ごとのパラメーター集計は各見出しでソートでき、天体名をクリックするとその天体だけを表示します。Ctrlクリックでは天体の選択を追加・解除します。複数天体を選択した場合は全体統計と各天体の統計を同時に表示します。
- 数値列の選択・編集・フィルター変更に合わせて、天体別の時系列／散布図、ヒストグラム、天体別平均±標準誤差のグラフを更新します。時系列の表示形式は `Scatter`（点のみ）、`Linear`（直線のみ）、`Scatter + dotted line`（点と点線）から選べます。時系列は最初の観測日の整数MJDを基準にして、横軸を `MJD − 61323 (days)` のような小さな値で表示します。`Reference MJD` を直接編集でき、`First day` で初期値へ戻し、`Absolute MJD` で基準差し引きを解除できます。Y₁・Y₂それぞれの天体を選択できます。別パラメーターを同じ天体で比較する場合は同じ天体を両方に指定し、同じパラメーターを2天体で比較する場合はY₁とY₂に別々の天体を指定します。複数天体の同時表示、AmpのNoise-level誤差棒、log10表示、拡大・移動にも対応します。log10では正の値だけを描画します。
- 各行の `Plot` チェックボックスで描画する／しないを切り替えます。表示中の行・選択範囲を一括で切り替えるボタンもあります。描画対象は天体・検索・数値フィルターと行チェックをすべて満たす行です。列統計の対象は引き続き `Visible rows`／`Selected rows` で指定し、`Plot` を外した行もその統計対象には含まれます。`Source means` グラフの平均・標準誤差は描画対象行から計算します。行チェックはUndo/Redo、ソート、保存・再読込に対応し、保存時には `# frinZtable plot-excluded:` コメントへ対象行番号を記録します。
- GUIグラフはパネルの横幅・高さ全体を使って表示します。下部パネルの境界をドラッグして高さを調整でき、`Expand graph` では表・統計パネルを隠してウィンドウ全体にグラフを広げます。`Back to table` で表に戻ります。`9:6 preview` を選ぶと書き出しと同じ横:縦=9:6のプレビューになります。書き出し形式は `PNG`・`PDF`・`EPS` から1つ選び、`Export …` を押します。選んだ形式だけを作り、時系列なら同じ形式のMJD軸版と `name_hour` のhour軸版を作成します。編集用Pythonスクリプトも1本保存します。hour軸は参照MJDからの経過時間で、参照MJDが未指定なら最初の観測日の整数MJDを基準にします。ヒストグラムなど時間軸を持たないグラフは1枚だけ作成します。保存ダイアログは読み込んだTSVと同じディレクトリで開き、CLIで相対パスを指定した場合もTSVの隣に保存します。既存ファイルは上書きせず、新しい名前を指定します。
- 生成したスクリプトはMatplotlibが入ったPython環境で実行でき、配色・背景はMatplotlib標準です。行データと軸・モード・天体・誤差棒・log10・ビン数・参照MJDなどの設定はスクリプト内に埋め込まれるため、再プロット用に管理するファイルは `.py` だけです。スクリプトを別の場所へ移動しても単独で実行できます。先頭の `FIGSIZE = (9, 6)`、DPIや描画コードを直接調整し、例えば `python3 name.py --style scatter-dotted --output revised.eps` で再生成します。時系列グラフは毎回 `revised.eps` と `revised_hour.eps` の両方を作成します。軸を片方だけにするオプションはありません。出力先を指定しなければ、スクリプトと同じディレクトリに `_replot.png` と `_replot_hour.png` を作成します。`--output` の拡張子に `.png`、`.pdf`、`.eps`、`.svg` を指定できます。余白を自動で切り詰めず、図全体の9:6を保持します。
- `Help / ヘルプ (F1)` はまずfrinZmainで実行可能な処理の一覧を表示します。処理名・オプションで検索し、希望する項目をクリックすると用途、実行例、現在のCLI定義・別名・既定値、関連仕様を表示します。`処理一覧に戻る` と `詳細をコピー` に対応します。`全仕様書・全オプション（全文）` には `--detail` ガイド、全CLI定義、README、`.mbcor`仕様を省略せず収録しています。
- Linuxでは `frinZtable --install-desktop` で現在の実行ファイルをアプリ登録します。アプリ一覧で `frinZtable` を検索して起動でき、TSVの「別のアプリケーションで開く」にも表示します。アイコンと `frinZtable.desktop` は `$XDG_DATA_HOME`（未指定時は `~/.local/share`）へ保存します。ランチャーの追加アクションからヘルプを直接開けます。ファイルを渡さずに起動した場合は `Open TSV…` またはドラッグ＆ドロップで読み込みます。バイナリの設置場所を変えた場合はその場所のバイナリで再登録します。
- `+ Calculated column` で `Amp / [Noise-level]` や `sqrt(E^2)` のような行ごとの計算列を追加できます。入力セルの変更に合わせて再計算します。演算子は `+ - * / ^`、関数は `abs, sqrt, ln, log10, exp, sin, cos` です。三角関数の入力はラジアンです。無効な計算結果は空欄になります。
- `Save table as…` は全行を元の順序で保存し、`Export view…` はフィルターとソートを反映した行を出力します。`Export statistics…` は列全体と天体別の統計をTSVに保存します。計算列は数値として出力し、式そのものは再読込されません。未保存の変更がある場合はファイル切替・終了時に確認します。

GUIを開かずに統計を確認することもできます。

```bash
./target/debug/frinZtable result.tsv --summary
./target/debug/frinZtable result.tsv --source 4U1755-3 --summary
# 複数天体を選び、GUIなしで9:6画像と再生成ファイルを保存
./target/debug/frinZtable result.tsv --source NRAO530,4U1755-3 --export-plot amp.png
./target/debug/frinZtable result.tsv --source NRAO530,4U1755-3 --export-plot amp.pdf
./target/debug/frinZtable result.tsv --y Amp --y2 Noise-level --reference-mjd 61323 --export-plot amp.png
./target/debug/frinZtable result.tsv --source A,B --y Amp --y-source A --y2 Amp --y2-source B --export-plot compare.png
./target/debug/frinZtable result.tsv --y Amp --y-source A --y2 Phase --y2-source A --export-plot amp_phase.png
./target/debug/frinZtable result.tsv --plot-style scatter-dotted --export-plot amp_dotted.png
./target/debug/frinZtable result.tsv --plot-mode sources --y Phase --export-plot phase.png
# 生成されたスクリプトで軸・タイトル・天体・出力形式を調整
python3 amp.py --sources NRAO530 4U1755-3 --title 'Two sources' --output amp_revised.pdf
python3 amp.py --xlim 0.20 0.35 --ylim 0 0.6
# デスクトップ環境で画面をPNGに保存して終了
./target/debug/frinZtable result.tsv --screenshot /tmp/frinZtable.png
# 起動時から処理一覧を表示
./target/debug/frinZtable result.tsv --manual
# 大きなグラフ表示で起動
./target/debug/frinZtable result.tsv --expand-graph
```

## Library API

`frinZ` can also be used as a Rust library without creating plots or sidecar files.

```rust
use frinZ::{delay_search, frequency_spectrum, read_cor, LibraryOptions, SearchMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cor = read_cor("data.cor")?;

    let mut options = LibraryOptions::default();
    options.search_mode = Some(SearchMode::Peak);

    let fringe = delay_search(&cor, &options)?;
    println!(
        "delay = {} sample, rate = {} Hz, snr = {}",
        fringe.analysis.residual_delay,
        fringe.analysis.residual_rate,
        fringe.analysis.delay_snr
    );

    let spectrum = frequency_spectrum(&cor, &options)?;
    for (freq_mhz, value) in spectrum.frequency_mhz.iter().zip(spectrum.spectrum.iter()) {
        println!("{freq_mhz}	{}	{}", value.re, value.im);
    }

    Ok(())
}
```

Useful public entry points are:

- `read_cor`, `read_cor_with_options`, `read_cor_bytes`: read `.cor` visibility data
- `apply_delay_rate_correction`: apply delay/rate/acceleration phase correction in memory
- `fringe_search`, `delay_search`: run delay/rate fringe search
- `frequency_spectrum`: return the complex cross-power spectrum with a MHz axis
- `read_bandpass`: read frinZ NPZ or legacy BIN bandpass tables

## Python ライブラリ

Python 3.10 以降と Rust のビルド環境で、リポジトリのルートから `python3 -m pip install ./python` を実行します。
`frinZrs` に Rust の解析処理と CLI が入っています。別途 `frinZ` コマンドをインストールする必要はありません。

### まず1回探す

```python
import frinZrs as frinZ

r = frinZ.search("data.cor", length=64)
print(r)
print(r.delay, r.rate, r.snr, r.amp, r.phase)
print(r.stations, r.az, r.el, r.hgt)
```

`frinZ --input data.cor --length 64 --search peak` に対応します。
`delay` は残差遅延 [sample]、`rate` は残差レート [Hz]、`amp` は振幅 [%]、`phase` は位相 [度] です。
複素平面は `r.plane`、軸は `r.analysis.rate_range` と `r.analysis.delay_range` から取れます。

### 読んで、補正して、もう一度探す

```python
raw = frinZ.read("data.cor", skip=10, length=64)
print(frinZ.search())
frinZ.timecorr(delay=0.01, rate=0.001)
print(frinZ.search())
freq_mhz, spec = frinZ.spectrum()
frinZ.read(raw)  # 元に戻す
```

- `read()` は現在のデータを返します。`read`、`search`、`spectrum` にファイル名、.cor の bytes、または読み込み済みのデータを渡すと、それが次の解析対象になります。`skip` と `length` はセクター数です。
- `raw.visibility` はセクター × チャンネルの complex64 配列です。`raw.times` はファイル先頭からの秒数で、欠測も反映します。旧版の `header(path)` と `visibility(path)` も使えます。
- `timecorr` と `bandpass` は補正済みのコピーを返し、以後はそのコピーを使います。繰り返すと補正が累積します。1回だけ試す場合は `search(delay=0.01, rate=0.001)` と書けます。
- `search(mode="group-delay")` で群遅延を求め、`r.analysis.group_delay.sigma_seconds` で標準誤差を確認できます。ほかに `"peak"`、`"deep"`、`"coherent"`、`"fringe"`、`None`（探索なし）が使えます。
- `search(drange=(-10, 10), rrange=(-0.1, 0.1), rfi=[(12, 18), (30, 32)])` で遅延 [sample]、レート [Hz]、除外周波数 [MHz] を指定します。

### 短時間変動を追う

frinZrs 5.7.2 から、`search` に `loop` を指定すると各区間の測定値を NumPy 配列で取得できます。
インストールまたは更新には `python3 -m pip install -U frinZrs` を使います。

```python
import frinZrs as frinZ

raw = frinZ.read("data.cor")
r = frinZ.search(length=16, loop=10, skip=8)  # frinZ.search(16, 10, 8) と同じ
print(r.time, r.amp, r.phase, r.snr)
print(r.obs_time, r.mjd, r.delay, r.rate, r.noise)
print(r.stations)             # 列順はファイル内の第1局、第2局
print(r.az, r.el, r.hgt)      # それぞれ (区間数, 2)
print(r.ant1_el, r.ant2_el)   # 各局の仰角の時系列

# 積分幅を変えて同じデータを再解析
fine = frinZ.search(length=1, loop="all")
```

- 最初の例では、先頭の8セクターを飛ばし、16セクターずつ最大10区間を重複なく解析します。`read` に `length` を指定すると、その範囲内だけを解析します。
- `r.time` はファイル先頭から各区間の開始までの秒数、`r.obs_time` は開始時刻（UTC）、`r.first_sector` はファイル内の先頭セクター番号（0始まり）です。記録の空白は時間軸に残ります。
- `r.az` は天体の方位角 [度]、`r.el` は仰角 [度]、`r.hgt` はアンテナの WGS84 楕円体高 [m] です。固定局の高さは全区間で同じです。`r.mjd` は区間開始の修正ユリウス日です。
- `r.ant1_az`、`r.ant1_el`、`r.ant1_hgt` は第1局の値です。第2局は `ant2_` を使います。単一区間の `search` と `spectrum` でも同じ名前が使え、両局をまとめた配列は形状 `(2,)` です。
- `loop="all"` は収まる全区間を解析します。Rust CLI と同じく末尾の余りを除きますが、1区間にも満たない場合は残り全体を1区間とします。実際の区間数は `len(r)` です。
- `loop` を指定した場合は `loop=1` でも時系列を返し、各区間のFFT平面は保持しません。`loop` を省略すれば従来の単一区間の結果と `.plane` が得られます。
- 群遅延の推定が失敗した区間では `delay` と `rate` が `NaN` になります。`r.group_delay_error` で理由を確認できます。

Matplotlib で振幅の時間変化を描く例です。

```python
import matplotlib.pyplot as plt

plt.plot(fine.time, fine.amp, ".", markersize=2)
plt.xlabel("Time from file start [s]")
plt.ylabel("Amplitude [%]")
plt.show()
```

### バンドパス校正

```python
frinZ.read("cal.cor")
bp = frinZ.bptable(search=True, save="bp.npz")
frinZ.read("target.cor")
frinZ.bandpass()
print(frinZ.search())
```

`bptable()` は現在のデータから複素校正表を作り、直近の表を記憶します。
`search=True` でピークを探索してから表を作ります。`save` を省略するとファイルは作りません。
`bandpass(bp)`、`bandpass("bp.npz")` でも表を選べます。
CLI の `--bandpass` と同じ段階で校正を適用するには `frinZ.search("target.cor", bandpass=bp)` を使います。
`frinZ.clear()` で現在のデータと校正表への参照を解除できます。

### 既存コマンド、作図、ファイル出力

```python
# 以下は同じ処理です。いずれか1行を実行します。
frinZ.run("frinZ --input data.cor --length 64 --search peak --plot --npz")
frinZ.run("data.cor", length=64, search="peak", plot=True, npz=True)
frinZ.plot("data.cor", length=64, search="peak", npz=True)
```

`run` はパッケージ内の Rust CLI を子プロセスで実行し、`subprocess.CompletedProcess` を返します。
`capture_output=True` で表示内容を `.stdout` と `.stderr` に取得できます。
引数はシェルを介さず渡すため、パイプやリダイレクトは使いません。
複数値は `drange=(-10, 10)`、ハイフン付きのフラグは `noise_stat=True` のように指定します。

`plot`、`noise_stat`、`stfft`、`inband`、`mkcor`、`uv`、`dynamic_spectrum`、`closure_phase`、`phase_reference`、`imaging`、`folding`、`maser`、`frmap` も同じ CLI を使います。
これらは入力ファイルを読み直すため、メモリ上の補正は引き継ぎません。必要な補正や校正表は `frinZ.plot("data.cor", delay=0.01, rate=0.001, bandpass="bp.npz")` のように渡します。

### Rust ライブラリ API を使う場合

`read_cor`、`delay_search`、`delay_search_at_times`、`fringe_search`、`frequency_spectrum`、`LibraryOptions` などの低水準 API も利用できます。
`delay_search` は Rust ライブラリの規約で行数を2のべき乗に拡張し、既定で5回反復します。
CLI の測定値を再現するときは、実セクター数、記録時刻、CLI の既定反復回数を使う `search` を選んでください。
インストール後のテストはルートから `python3 -m unittest discover -s python/tests -v` で実行できます。

## Usage

### Basic Syntax

```bash
frinZ [OPTIONS]
```

### Input Options

#### Single File Analysis
```bash
# Basic fringe fitting
frinZ --input data.cor

# With integration time and loop count
frinZ --input data.cor --length 30 --loop 5

# Skip first 10 seconds
frinZ --input data.cor --skip 10
```

#### Precision group delay on a single baseline

```bash
frinZ --input target.cor --search group-delay --length 60 --loop 24 --output
```

For native `.cor` cross-correlations, `group-delay` finds a delay/rate peak and
jointly refines both parameters in double precision on the complex visibilities.
An arbitrary constant phase is fitted. The residual delay refers to the first
recorded sector of each window, after any manual correction. The fringe rate
is referenced to the observing frequency in the header. Actual timestamp gaps,
bandpass gains, channel flags and the wideband phase drift enter the fit.
`--length` counts sectors. The example gives 60-second windows for 1-second sectors.
`--drange` (samples) and `--rrange` (Hz) can select a fringe lobe with prior information.
`--iter` controls the seed grid (one refinement by default in this mode).

The terminal and `*_group_delay*.tsv` report these additional fields.

| Field | Meaning |
| --- | --- |
| `GroupDelay` | Residual group delay in seconds. `Res-Delay` gives the same estimate in samples. |
| `SigmaDelay` | Formal 1σ error in ps, from independent per-visibility phase-quadrature residuals and the joint fit curvature. |
| `SNRq` | Coherent amplitude divided by the estimated noise in one quadrature. |
| `B_rms` | RMS frequency spread in MHz, counting each contributing visibility. |
| `Ambiguity` | Exact repetition interval in ns at fixed rate, from the common spacing of the retained channels. Gaps can also produce strong sidelobes inside this interval. |
| `Nvis` | Number of contributing time–frequency samples after flags and DC exclusion. |
| `Fit` | `ok` for an interior local maximum, `delay_only` for a fixed rate or a single epoch, `no_noise_dof` if there are too few independent samples to estimate an error. Failed fits carry a reason and NaN estimates. |

`SigmaDelay` assumes a detected fringe on the correct lobe and independent noise.
At high S/N, with a flat spectrum and uniform noise, the thermal error is approximately
`1 / (2π B_rms SNRq)` with bandwidth in Hz. The reported covariance also accounts for
the fitted phase, rate and channel-dependent noise. A histogram RFI mask derived
during the run acts on the diagnostic planes after the search. Load a saved mask
with `--rfi MASK.npz` to use its flagged channels in the fit.
[VLBA Scientific Memo 33](https://science.nrao.edu/facilities/vlba/publications/memos/sci/sci33memo.pdf)

A single baseline measures the sum of the geometric residual and differential
clock, signal-path and propagation delays, with possible source-structure bias.
Nearby calibrator scans bracketing the target can transfer the common baseline
term through `--phase-reference`. Absolute accuracy also depends on differential
atmosphere, instrumental stability and the reference-source model. Use independent
check-source scans to measure the accuracy of that transfer.
[Schwab & Cotton (1983)](https://adsabs.harvard.edu/pdf/1983AJ.....88..688S)

In Rust, choose `SearchMode::GroupDelay` and read `analysis.group_delay`.
`search_cor_bytes` uses the recorded sector epochs. For an in-memory `CorData`
buffer with gaps, pass its sector times to `delay_search_at_times`. The plain
`delay_search` helper assumes uniform sector spacing.

#### Phase Reference Analysis
```bash
# 110 m baseline: global quadratic phase model
frinZ --phase-reference poly2 cal.cor target.cor
# Alias with the same arguments
frinZ --phsref poly2 cal.cor target.cor

# VLBI: quadratic trend plus locally interpolated atmospheric residual
frinZ --phase-reference hybrid cal.cor target.cor 60 120 3 --search peak
# Interpolate phase/delay values and the measured fringe-rate derivatives
frinZ --phase-reference hermite cal.cor target.cor 120 360 10000 --search peak --npz
# Arguments: mode calibrator target cal_length target_length loop
# Modes: poly2, linear, nearest, hybrid, hermite
```

Phase referencing connects calibrator phases using the measured fringe rate and
the actual time between windows (including scan gaps). Phase-reference analysis uses
`--search peak` by default for both inputs and retains phase/delay/rate samples without requiring
`--plot`. Choose integration lengths short enough to measure each scan, and a
loop count large enough to cover the data; one sample cannot define a quadratic.
`--search peak` can also be specified explicitly.
The first valid calibrator window start is the common time origin for the fit,
target correction, and both NPZ time axes. The fitted phase intercept is retained.
With `--npz`, `reference_epoch_unix_s`, `calibrator_rate_hz`, and the f64
`calibrator_connected_phase_deg` are saved for checking the phase connection.
Rate prediction across a gap must be accurate to within half a turn to select
the correct branch; a smooth fit alone does not prove that the connection is unique.

The transferred model is `phase(t, f) = phase_at_band_edge(t) + 2*pi*f*delay(t)`,
where `f = channel * sampling_speed / FFT` is the offset from the observing
frequency in the header and delay is in seconds. The selected mode fits or
interpolates both the connected phase and delay at the same window-start epochs.
Rate selects the phase turns and is already represented by the phase's time
evolution; it is not added a second time. Manual delay/rate/acceleration/jerk/snap
corrections are restored to the original input frame before transferring the model.
`hermite` matches phase and delay at each solution epoch and uses `360*rate`
(degrees/s) and `rate/reference_frequency` (s/s) as their derivatives, matching
the non-dispersive wideband rate convention of the fringe search. It propagates
endpoint solutions using their rates outside the sampled range. Other modes keep
their existing polynomial/interpolation behavior for both phase and delay.
`--frequency`, `--scan-correct`, and `--spike34` are not supported in this mode.
NPZ diagnostics also include `reference_frequency_hz`, `calibrator_delay_s`,
`calibrator_fit_delay_s`, `target_model_phase_deg`, and `target_model_delay_s`.

For independent single-baseline measurements rather than cumulative integration:

```bash
python3 tools/phase_reference_measurements.py \
  --original target.cor --corrected target_phsref.cor \
  --frinz target/release/frinZ --output analysis/phase-reference \
  --bin-seconds 1800 3600
```

This tool requires NumPy and Matplotlib. It creates disjoint wall-clock bins
anchored at the first target timestamp and searches delay/rate independently in
each bin. `--length` counts sectors in frinZ, so a 3600-second wall-clock bin
containing scan gaps generally has less than 3600 seconds of exposure. Empty
bins and partial end bins are retained and flagged. Inputs must have matching
epochs and constant, known sector integration durations.

Outputs include `measurements.csv`, vector SVG/PNG figures, per-bin logs and
complex-fringe diagnostics, and a manifest with input/binary/script hashes.
Amplitudes remain in frinZ's uncalibrated percent convention, not Jy. Error bars
use real/imaginary off-delay noise estimates and are high-S/N statistical
approximations; gain and phase-transfer systematics are not included. The
legacy frinZ S/N convention is preserved separately. A noise-debiased long/60-s
power ratio provides a coherence diagnostic, also affected by amplitude
variability; it is not a calibrated correction factor. Non-overlapping data
bins may still share calibration errors.

### Analysis Options
- `--noise-stat` でDelay–Rate平面の雑音分布を調べます。TSVとNPZには全セル（`all`）、ピークの行・列などを除いたセル（`off`）、さらに高振幅の裾を除いたセル（`clean`）の統計を保存します。6枚のPNGでは3標本と理論分布を重ねて比較できます。[集計方法とSIGMAGEMの実例](docs/noise-stat.md)を参照してください。

#### Frequency Domain Analysis
```bash
# Cross-power spectrum instead of fringe
frinZ --input data.cor --frequency
```

#### Precise Search Mode
```bash
# Enable iterative search with custom iterations
frinZ --input data.cor --search --iter 5

# Short-time fringe FFT: 60-sector window, 10-sector hop, up to 100 windows
frinZ --input data.cor --search --length 60 --stfft 10 --loop 100

# With search windows
frinZ --input data.cor --search --delay-window -10 10 --rate-window -0.1 0.1
```

#### In-band Fringe Search
```bash
# Split 512 MHz bandwidth into 128 MHz subbands and read the zero-delay/rate cells
frinZ --input data.cor --inband 128
```

`--inband` takes a power-of-two width in MHz and writes `frinZ/inband/*_inband<width>MHz.txt`, for example `*_inband256MHz.txt`. Without `--search`, no delay/rate search is performed and the zero-delay/zero-rate cell is reported. Add `--search peak` or `--search deep` to search each in-band subband.


#### Manual Corrections
```bash
# Apply delay and rate corrections
frinZ --input data.cor --delay-correct 5.2 --rate-correct -0.03
```

#### 補正済み `.cor` の保存 (`--mkcor`)

```bash
# Apply the correction to every sector and frequency channel
frinZ --input data.cor --rate -0.002 --mkcor

# Compare the numerical analysis results
frinZ --input data.cor       --rate -0.002 --length 360 --loop 100000 --search
frinZ --input data_mkcor.cor              --length 360 --loop 100000 --search
```

`--mkcor` は全セクター・全周波数チャンネルに補正を適用して、入力と同じディレクトリに `*_mkcor.cor` を保存します。既存の出力ファイルは上書きしません。256 byteのファイルヘッダーでは局2のクロック係数に適用済みの補正を反映し、各128 byteのセクターヘッダーと複素スペクトルの配置は保持します。

補正時刻 `t` [s] は各セクターの開始時刻（秒・ナノ秒）とファイル先頭セクターの開始時刻との差です。結合した観測に空白がある場合も、その経過時間を含めます。通常解析の手動補正と `--mkcor` は、この時刻と同じ補正処理を使います。上記2つの解析では、ファイル名に由来するLabelを除く数値結果が一致します。解析時に `*_mkcor.cor` へ同じ手動補正を重ねて指定すると、補正が二重に適用されます。

各チャンネルの補正には、rateから生じる時間依存の遅延も含めます。低周波端の観測周波数を `nu_ref` [Hz]、そこからのチャンネル周波数差を `f` [Hz]、定数遅延を `tau0 = delay_samples / sampling_speed` [s] とすると、複素可視量に次の位相因子を掛けます。

```text
P(t) = rate*t + acel*t^2/2 + jerk*t^3/6 + snap*t^4/24
time_varying_delay(t) = P(t) / nu_ref
correction(f,t) = exp(-i*2*pi*[f*tau0 + (1 + f/nu_ref)*P(t)])
```

`P(t)` は `nu_ref` での位相変化 [cycle] です。`f*P(t)/nu_ref` がチャンネルごとの位相傾斜を補正する項で、長い観測での遅延ドリフトも補正します。`--mkcor --search` を指定した場合は、手動補正後に求めた全帯域・全観測の残差delay/rateも加えて保存します。

### RFI Mitigation

```bash
# Exclude frequency ranges (MHz)
frinZ --input data.cor --rfi "100,120" "400,500"
```

### Bandpass Calibration

```bash
# Generate bandpass table
frinZ --input cal.cor --bandpass-table

# Apply existing bandpass calibration
frinZ --input data.cor --bandpass /path/to/bandpass_table.npz
```

### Output Options

#### Text Output

標準出力と解析結果TSVの `Res-Delay / Res-Rate` は、入力corに対する補正量（手動補正値＋検索で求めた追加残差）を表示します。`--search` のみでは推定値、`--delay/--rate` のみでは指定した補正値、併用時は両者の合計です。時間領域の図では、既存の residual 欄に追加残差、corrected 欄に手動補正値を表示します。

```bash
# Save analysis results to text files
frinZ --input data.cor --output

# Show header information
frinZ --input data.cor --header
```

Amp [%] は標準出力、解析結果TSV、add-plot TSV、および図中のPeak Amp注記で、仮数の小数点以下8桁の指数表記（`%.8e` 相当、有効数字9桁）を使います。フラックス較正などの後処理で、テキストから [%] に換算済みのfloat32の振幅をビット単位で復元できます。この保証はAmp列の有限値をfloat32として読み戻す場合に適用します。

Python でAmpを読み込む例（列番号は0始まり）:

```python
import numpy as np

# 通常の解析結果TSV: Ampは5列目。
amp_percent = np.loadtxt("result.tsv", delimiter="\t", usecols=4,
                         dtype=np.float32, ndmin=1)
# add-plot TSV: Ampは2列目。
amp_series_percent = np.loadtxt("add_plot.tsv", delimiter="\t", usecols=1,
                                dtype=np.float32, ndmin=1)
```

Python標準の `float` は64 bitです。Ampは `np.float32` を指定して読み込んでください。復元した値を使う計算結果の一致には、計算で使う型・式・演算順序も揃える必要があります。

#### Plotting

PNGは標準で描画したRGB画素をそのまま可逆圧縮し、1回で保存します。減色による色の変化を避けられますが、以前よりファイルが大きくなることがあります。解像度や出力名は変更していません。

過去のPNGのバイト列を再現したい場合は、同じフォントと圧縮ツールを使って `FRINZ_PNG_MODE=legacy frinZ --input data.cor --plot` を実行してください。`frinZtable` と `pulsar_gating` のPNG保存でも同じ環境変数が使えます。`tools/frinZinband.py` では `--pngquant` で減色を指定できます。[描画速度の計測結果と画素の比較手順](docs/frinz-plots.md)を参照してください。

```bash
# Generate fringe plots
frinZ --input data.cor --plot

# Time series plots
frinZ --input data.cor --add-plot

# Cumulative SNR plots
frinZ --input data.cor --cumulate 10
```

#### フリンジ位相の unwrap (`--add-plot`)

`--add-plot` の `*_phase_unwrapped*.png` は、各解析区間の残差フリンジレートから隣接点間の位相変化を予測し、測定位相に360°の整数倍を補って描画します。入力は測定位相 `phi[i]` [deg]、経過時間 `t[i]` [s]、残差レート `r[i]` [Hz] です。通常の時系列では各区間の開始時刻を位相の基準とし、その開始時刻間の経過時間を使います。

両端のレートの平均を使って予測位相差を求め、測定位相差に加える回転数を最も近い整数に丸めます。unwrap 後の位相 `Phi[i]` は次式で順に計算します。

```text
Phi[0] = phi[0]
dt = t[i] - t[i-1]
predicted_delta = 360 * (r[i-1] + r[i]) / 2 * dt
observed_delta = phi[i] - phi[i-1]
turns = round((predicted_delta - observed_delta) / 360)
Phi[i] = Phi[i-1] + observed_delta + 360 * turns
```

この計算は、`observed_delta + 360 * turns` がレートによる予測に最も近くなるように回転数を選びます。例えば、30秒間隔でレートが一定の `0.1 Hz` なら予測位相差は `1080°`（3回転）です。測定位相が `10° → 10°` でも、unwrap 後は `10° → 1090°` になります。

通常の隣接位相差だけを使う unwrap は、点間の位相変化が半回転以内という仮定に依存します。レートを使うことで、点間に半回転を超える変化や複数回転があっても回転数を推定でき、位相ドリフトや揺らぎを時系列として追いやすくなります。レートは360°の整数倍を選ぶために使い、測定位相の揺らぎは保持します。

レートの推定誤差や急変、低SNRによる位相誤差で、予測と実際の位相変化が約180°以上ずれると回転数を誤る可能性があります。SNRによる重み付けや外れ値除外は行いません。また、最初の位相をそのまま起点にするため、絶対位相の360°の整数倍の不定性は残ります。位相・時刻・レートの配列長が一致しない場合は、隣接位相差が `+180°` を超えると `-360°`、`-180°` を下回ると `+360°` を累積補正する通常の unwrap に切り替わります。位相が2点未満ならそのまま返します。

unwrap は描画用に計算します。通常の位相PNG、add-plot TSVの `Phase` 列、`--npz` で保存する `phase_deg` は元の測定位相です。実装は [utils.rs の `unwrap_phase_with_rate`](src/frinZmain/utils.rs) と [plot.rs の `add_plot`](src/frinZmain/plot.rs) を参照してください。

### Advanced Examples

#### Complete Analysis with All Options
```bash
frinZ --input data.cor \
  --length 60 --loop 10 --skip 5 \
  --search --iter 3 \
  --delay-window -20 20 --rate-window -0.05 0.05 \
  --rfi "150,200" \
  --plot --add-plot --output \
  --bandpass cal_bandpass.npz
```

#### Phase Reference with Custom Parameters
```bash
frinZ --phase-reference linear cal.cor target.cor 30 60 5 \
  --search --plot --output
```

### Pulsar Gating Analysis

```bash
# Known pulsar mode (period is given)
pulsar_gating --input data.cor \
  --period 0.253 --dm 26.7 \
  --bins 128 --on-duty 0.12

# Unknown pulsar mode (period/DM estimated from data)
pulsar_gating --input data.cor --bins 128 --amp-threshold 0.015

# Search for the missing parameter
pulsar_gating --input data.cor --period 0.253 --estimate-dm
pulsar_gating --input data.cor --dm 26.7

# Evaluate sensitivity to period/DM and measure time-block scatter at the nominal gate
pulsar_gating --input data.cor --period 0.253 --dm 26.7 \
  --period-grid 0.2529:0.2531:9 --dm-grid 20:34:8 --noise-block-seconds 30
```

Build or run `pulsar_gating` from the local-only tools package:

```bash
cargo build -p frinZ-tools --bin pulsar_gating --release
# or
cargo run -p frinZ-tools --bin pulsar_gating --release -- --help
```

`pulsar_gating` creates outputs under `frinZ/pulsar_gating/<input-stem>/` next to the input `.cor`. Progress goes to stderr, including sector counts, search trials, grid trials, and time blocks.

#### Modes

- With `--period`, the pipeline folds at that period and gates on the folded profile. `--dm` applies the supplied DM and `--estimate-dm` searches for DM. With period alone, the pipeline folds at zero dispersion correction.
- With `--period` omitted, the pipeline estimates period from detected-amplitude FFT peaks with fringe-spacing diagnostics. It uses a supplied `--dm` during period search, or estimates DM after finding a period. The handoff records the parameters used for gating.

#### Core algorithm flow

1. Read `.cor` sector timestamps and effective integration times. Fold using recorded midpoints and weight by effective exposure. For older files with all timestamp fields unset, the tool reports its fallback to cumulative exposure.
2. Detect narrowband RFI and build channel-wise detected-amplitude time series.
3. Find significant amplitude FFT peaks. Fringe rate peak spacing is a diagnostic candidate and requires at least three peaks; gaps may contain missing harmonics.
4. Compare each candidate, its half period, and its double period. Refine using evidence for a folded profile against a constant model, penalizing the number of fitted phase means (BIC gain must exceed 10). The period FFT requires uniform spacing between sector midpoints and at least 16 sectors.
5. Estimate DM with a coarse/fine dedispersion scan using a common valid time interval for every trial in each grid. A separate sub-band phase fit provides diagnostics; its R² does not validate the selected scan DM.
6. Run known-mode gating with the selected parameters.

Dedispersion interpolates detected amplitudes, preserving exact endpoints and gaps. Full-band time samples that cannot be reconstructed are missing, and empty phase bins are `NaN`. Fold and phase heatmaps weight each sample once by effective exposure. `*_profile.csv` includes `exposure_s`. On/off selection uses observed bins and reserves at least two off bins (`--bins` must be at least 3).

`*_gated_visibilities.csv` separately records complex on/off means and their difference, with channel-specific exposure weights. Dispersion shifts the gate applied to original complex samples rather than interpolating their fringe phase. Original residual fringe phase is retained; this product does not apply fringe stopping or calibration.

Estimated/refined period and estimated DM are printed to stdout.

#### Period/DM sensitivity and time-block covariance

`--period-grid` and `--dm-grid` take `MIN:MAX:COUNT`, with inclusive endpoints, uniform spacing, and at least two points per specified axis. An omitted axis uses the nominal parameter, with DM zero when no value was applied. The grid reselects the gate at each trial using the same valid amplitude times, and applies it to a shared set of raw spectra. The ordinary gating products use the nominal parameters. `--noise-block-seconds` also works independently of the grid and reuses the nominal gate over successive blocks of the original data.

| Output suffix | Contents |
| --- | --- |
| `_gating_diagnostics.txt` | Run parameters, input resolution, common exposure, diagnostic results, and statistical assumptions |
| `_gating_grid.csv` | Per-trial S/N, on-minus-off amplitude, exposures, and complex visibility difference |
| `_gating_grid_covariance.csv` | Band covariance of period, DM, amplitude contrast, Re and Im, plus per-channel Re/Im covariance |
| `_gating_grid_channels.csv` | Per-trial complex visibility differences and exposures by channel (`--full-output`) |
| `_gating_noise_blocks.csv` | Nominal off-pulse and on-minus-off complex band means and exposures by time block |
| `_gating_noise_covariance.csv` | Scatter in off-pulse and on-minus-off block means for the band and individual channels |

The covariance CSVs record the upper triangle, means, and the number of usable trials or blocks. The diagonal gives sample variances, and entries with fewer than two samples are `NaN`. The grid uses equal weights and characterizes sensitivity over its chosen bounds. P/DM covariance includes the geometry of the grid. The time-block scatter describes repeatability at the specified block width and can include effects from noise, fringes, the instrument, and the sky. Attributing it to a particular error source requires independent observables or a calibration model.

#### Noise evaluation before/after gating

`pulsar_gating` evaluates noise in two stages.

1. **Before gating (folded profile)**
   - On-pulse bins are chosen by `--on-duty` (largest folded amplitudes).
   - Off-pulse bins are the remaining observed bins; missing bins are excluded.
   - `off_mean` and `off_sigma` are computed from off-pulse folded amplitudes.
   - `Estimated S/N` is:
     - `(peak_amp - off_mean) / off_sigma`

2. **After gating (on/off weighted aggregation)**
   - Time-domain means are computed from dedispersed sector amplitudes:
     - `on_mean`: weighted mean over on-pulse sectors
     - `off_mean`: weighted mean over off-pulse sectors
     - `off_sigma`: standard deviation of off-pulse sector amplitudes
   - `Gated time S/N` is:
     - `(on_mean - off_mean) / off_sigma`
   - `Gated profile S/N` uses the peak and off-pulse noise of the folded profile, in the same amplitude units. Subtracting the off mean preserves that S/N; it is not a new independent detection significance.

In stdout and `*_summary.txt`, these appear as:
- `Estimated S/N` (pre-gating folded profile)
- `Gated on-mean`, `Gated off-mean`, `Gated off σ`
- `Gated time S/N`
- `Gated profile S/N`, `Gated profile σ`

#### ゲーティング前後のノイズ評価（日本語）

`pulsar_gating` では、ノイズ評価を次の2段階で行います。

1. **ゲーティング前（folded profile）**
   - `--on-duty` で指定した割合だけ、振幅の大きい位相ビンを on-pulse として選択します。
   - 残りの観測済み位相ビンを off-pulse とし、欠損ビンは平均・標準偏差から除外します。
   - off-pulse の振幅から `off_mean` と `off_sigma` を計算します。
   - `Estimated S/N` は次式です。
     - `(peak_amp - off_mean) / off_sigma`

2. **ゲーティング後（on/off 重み付き集約）**
   - dedispersed したセクター振幅から次を計算します。
     - `on_mean`: on-pulse セクターの重み付き平均
     - `off_mean`: off-pulse セクターの重み付き平均
     - `off_sigma`: off-pulse セクター振幅の標準偏差
   - `Gated time S/N` は次式です。
     - `(on_mean - off_mean) / off_sigma`
   - `Gated profile S/N` は、folded profile のピークと off-pulse ビンのノイズから計算します。off 平均の減算では S/N は変わらず、独立した検出有意度ではありません。

`stdout` と `*_summary.txt` では、主に以下の項目として表示されます。
- `Estimated S/N`（ゲーティング前 folded profile）
- `Gated on-mean`, `Gated off-mean`, `Gated off σ`
- `Gated time S/N`
- `Gated profile S/N`, `Gated profile σ`

#### Main outputs (current default)

- `*_rate_spectrum.png` – rate profile with threshold/periodic markers.
- `*_rate_spectrum_above_amp.csv` – points above `--amp-threshold`.
- `*_rate_spectrum_periodic_peaks.csv` – periodic peak candidates used for period spacing.
- `*_rate_diff_folded_profile.png` – amplitude fold at the selected period (`--full-output` and available fringe-spacing diagnostics).
- `*_dm_fit_points.csv` – DM fit points and residuals (when DM estimation succeeds).
- `*_unknown_handoff.txt` – estimated `period`, `dm`, and reproducible command.
- `*_profile.csv`, `*_folded_profile.png` – fold result and phase-bin exposures from known mode.
- `*_gated_visibilities.csv` – phase-preserving complex on/off means, difference, and per-channel exposures.
- `*_gated_spectrum_difference.csv`, `*_gated_spectrum.png`
- `*_gated_profile.csv`, `*_gated_profile.png`
- `*_onoff_pulse_bins.txt`, `*_summary.txt`
- `*_dedispersed_time_series.csv`, `*_dedispersed_time_series.png` (`--full-output`)
- `*_phase_freq_before_gating.png`, `*_phase_freq_after_dm_before_gating.png` (when DM is specified), `*_phase_freq_after_gating.png`
- `*_gated_spectrum_on.csv`, `*_gated_spectrum_off.csv` (`--full-output`)
- `*_gated_time_series.csv`, `*_gated_time_series.png` (`--full-output`)
- `*_gated_time_series_diff.csv`, `*_gated_time_series_diff.png` (`--full-output`)

#### Notes

- `--period` is the apparent period in the observation time frame. Barycentric timing, spin-down, and binary motion are not modeled.
- Over a span `T`, a small period error `ΔP` accumulates about `T × |ΔP| / P²` cycles of phase drift. If the period is rounded, run with the known `--dm` and omit `--period` to refine the apparent period. Use the period in `*_unknown_handoff.txt` for repeatable folding.
- Channel delay correction cannot recover structure smeared within a channel or a sector integration; increasing `--bins` does not increase the input time resolution.
- Explicit `--amp-threshold` values are respected; automatic threshold relaxation applies only when the option is omitted.
- Recent versions intentionally reduce redundant CSV/PNG generation to shorten runtime and reduce disk usage.
- Legacy files from older naming/output schemes are cleaned up automatically when running `pulsar_gating`.

## 出力ファイル名の補正接尾辞

frinZ の解析結果はすべて元 `.cor` の親ディレクトリ直下の `frinZ/` にまとめます。bandpass、RFI、contamination subtractionなどの処理ごとに親直下へ別ディレクトリは作りません。

frinZ の通常解析と派生解析は、基本stemの解析product名の後に補正接尾辞を付けます。接尾辞の順序は常に `bp` → `rfi` → `contamisubt` → `spike34`（in-beam解析では最後に `inbeam`）です。補正の組合せが変わってもproductまでの共通部分をワイルドカードで選択できます。

- 補正なし: `..._len60s_delay_rate_search.txt`
- bandpass: `..._len60s_delay_rate_search_bp.txt`
- bandpass + RFI: `..._len60s_delay_rate_search_bp_rfi.txt`
- bandpass + RFI + contamination subtraction + spike34: `..._len60s_delay_rate_search_bp_rfi_contamisubt_spike34.txt`
- cumulate: `..._len60s_SIGMAGEM_cumulate60_bp_rfi_contamisubt_spike34.png`

この規則はTXT/TSV/PNG/NPZを含む全通常出力に共通で、`delay_rate_search`、`freq_rate_search`、`spectrum`、`bptable`、dynamic spectrum、add plot、cumulate、WWZ、STFFT、Allan deviation、in-band、header、contamination handoff、およびNPZ sidecarへ適用されます。例えば `*_delay_rate_search*.txt` で補正の有無を問わず同じ解析productを、`*_delay_rate_search_bp_rfi.txt` でbandpass+RFIだけを選択できます。

## YAMAGU34 spike correction diagnostics (`--spike34`)

`--spike34 <YAMAGU34_AUTO.cor>`（旧名 `--spike34m` / `--spike34mcorr` も使用可能）は、時間・周波数方向に相互相関をコヒーレント積分するための位相補正です。まず全帯域の delay/rate を適用します。次に、帯域に共通する残留位相の時間変化を記録時刻に対する最大4次の多項式で推定し、観測周波数に比例する位相回転を適用します。時間補正後の積分スペクトルからチャンネル位相を推定し、帯域の共通位相に揃えます。チャンネルごとの推定にはコヒーレント SNR が十分なデータを使い、弱いチャンネルの位相はスパイクで区切った同じ区間内から補間します。推定にはスパイクのチャンネルと指定した周波数 RFI マスクを除外します。通常解析では積分窓ごとに補正を推定し、推定に使えるチャンネルが少ない窓では全帯域補正まで適用します。

自己相関ファイルはヘッダー上 `ant1=YAMAGU34` かつ `ant2=YAMAGU34` で、ファイル名内の `yyyydddhhmmss` が `--input` と一致する必要があります。`--input` の基線には YAMAGU34 が必要です。

全ファイルの診断出力は `--input` の親ディレクトリ直下 `frinZ/spike34/` に保存します。

- `*_spike34_time_phase.tsv` は全帯域 delay/rate 後と spike34 補正後に実測した共通位相の時系列、および適用した時間位相を記録します。
- `*_spike34_spectrum_before_after.tsv` と `.png` は全帯域補正後と spike34 補正後の積分スペクトルを比較します。TSV には raw スペクトル、全帯域 delay/rate、適用したチャンネル位相も記録します。
- `*_spike34_rawvis_phase.png` と `*_spike34_rawvis_corrected_phase.png` は時刻・周波数ごとの位相を表示します。
- `*_spike34_spikes.tsv`、`*_spike34_delay_rate.tsv`、`*_spike34_fit_residual.tsv` と `.png`、`*_spike34_phase_offset.tsv` では、スパイクの検出結果と区間ごとの位相・delay/rate を診断できます。

通常解析の出力名にも `_spike34` が付きます。フリンジの振幅と SNR を比較するには次のように実行します。

```bash
frinZ --input YAMAGU34_HITACH32_yyyydddhhmmss.cor \
      --spike34 YAMAGU34_YAMAGU34_yyyydddhhmmss.cor \
      --search peak --spectrum --output
```

## フリンジサーチを使わない単一点源の測定

`--measure-point L_MAS M_MAS` は、指定位置近傍の相対位置、相関振幅、時間ブロック別の統計誤差と共分散を JSON に出力します。測定対象は未分解の定常単一点源です。初期値の 0 0 は観測の位相中心を表します。

```sh
frinZ --input target.cor --imaging --measure-point 0 0
frinZ --input target.cor --fringe-rate-mapping lag:10 --measure-point 0 0
frinZ --input target.cor --in-beam --reference-cor reference.cor --measure-point 0 0
frinZ --input target.cor --imaging direct size:64 --npz
```

同時観測の基準源を指定すると、強度比と基準源からの相対位置も求めます。最後の例は w 項を含む直接合成による dirty image の作成です。[測定式、誤差の解釈と再現試験](docs/point-measurements.md) を確認してください。

## Contamination handoff (`--contamination`)

`frinZ --contamination` は元 `.cor` を解析し、flux が複素コンタミモデルを推定するための `*_contamination.npz` handoff を作成します。この初回解析では天体信号を減算しません。次に `flux --contamination` がC/Xそれぞれ通常出力と同じprefixの `obscode_***_{c,x}_contamisubt_model.npz` を生成し、元 `.cor` は読みません。最後に `frinZ --input ORIGINAL.cor --contamination-subtract MODEL.npz`（別名 `--contamisubt`）が元 `.cor` と補正テーブルを同時に読み、private copy-on-writeメモリ上で減算して通常解析を続けます。元 `.cor` は維持し、`*_contamisubt.cor` は生成しません。減算解析も通常解析と同じ元 `.cor` 親の `frinZ/` 配下へ保存し、親直下に `contamisubt/` は作りません。出力名はproduct名の後に `_contamisubt` を付けて区別します。

`--raw-visibility` の出力ディレクトリは `frinZ/rawvis/`、ファイル名は `_rawvis` 接尾辞です。raw visibilityは `.cor` 読み込み直後のrow-major `[sector,channel]` で、ACF規格化、rebin、padding、bandpass補正より前の値です。`--delay` または `--rate`（両方可）を指定すると、元データ図に加えて同じ補正を全時間・全周波数セルへ適用した `*_rawvis_corrected_delay_rate_heatmap_{amp,phase}.png` を出力します。 `--npz` を付けると `*_rawvis.npz` に `freq`/`frequency_mhz`（MHz）、`time_sec`、`phase`（rad、[time,channel]）、`phase_deg`、複素 `visibility` を保存します。

fluxへ渡すglobにはtargetとgain天体の両方を含めます。fluxは前後gainの実測raw複素スペクトルを時間補間し、既知座標の幾何位相と `flux:`/gain flux比からtarget grid上のコンタミ配列を作ります。model v5はC/X別ファイルで、direct arrayを保持せず、gain複素スペクトル、各sectorの時刻・幾何遅延、周波数軸、フラックス比、窓ごとの複素規格化係数だけを小容量テーブルとして保持します。frinZ `--contamisubt` は元 `.cor` のcopy-on-writeビュー上で同じ補正量を再構成して減算します。このv5経路では別bandpass表は必須ではありません。v4以前のhandoffだけの場合はscalar逆投影へフォールバックし、flat complex bandpassならdelay面残差のWARNを出します。

handoff は欠測を含む実セクター時刻と元のFFTチャネル軸を保存します。`--fft-rebin` 指定時も生データ配列は元の幅です。`peak_delay_sample` と `peak_rate_hz` は補正済み平面で実際に選んだセルの座標で、探索で適用した遅延とレートは `metadata_json.phase_correction` に入ります。複数窓を `output:NAME.npz` で指定した場合は `NAME_sector<N>.npz` に保存します。

減算時は元 `.cor` のFFTサイズ、サンプリング周波数、補正窓のセクター時刻を照合します。旧版が欠測区間の時刻を等間隔で補ったテーブルは、元観測から handoff と補正モデルを再生成してください。

`flux --contamination` の `c:`/`x:` はこの `*_contamination.npz`（複数・ワイルドカード可）、`ra:HHMMSS`/`dec:DDMMSS` は位相中心基準の J2000 絶対座標、`flux:mJy` は基準周波数のフラックス、`alpha` は `S_nu ∝ nu^alpha` です。方向余弦は `l=cos(dec)*sin(ra-ra0)`、`m=sin(dec)*cos(dec0)-cos(dec)*sin(dec0)*cos(ra-ra0)` です。

帯域 `b` の座標位相を `G_b(t)=phase_sign*2*pi*uv_sign*(u*l+v*m)` とすると、flux は全時刻を `V_i=A_i exp(i theta_target)+S_contam exp(i(G_i+theta_contam))+N_i` で複素fitします。`A_i>=0` は時刻ごとに自由で、C/X の `theta_target` と `theta_contam` は独立です。最初の観測位相への強制整列やdelay/rateの再探索は行いません。二天体fitは複素scalarで行い、補正テーブルの生成と適用には正確な生UVW・時刻・周波数グリッドを使用します。`fit:off` は外部座標を固定し、`fit:on` は同じ複素残差で位置も推定します。

複素減算は `Vobs=Vtarget+Vcontam+N`、`Vclean=Vobs-Vcontam`。`before` は減算前、`after` は複素減算後の振幅です。

```bash
# 1. target と前後gainの handoff を作成
frinZ --input target.cor --length 480 --loop 3 --contamination
frinZ --input gain_before.cor --length 480 --loop 1 --contamination
frinZ --input gain_after.cor  --length 480 --loop 1 --contamination

# 2. flux がコンタミモデルを推定（元 .cor は読まない）
flux ... --contamination ... ra:... dec:... flux:10 fit:on

# 3. 元 .cor へテーブルをメモリ内適用し、そのまま通常解析
frinZ --input ant1_ant2_yyyydddhhmmss_c.cor \
  --contamination-subtract i25314x_frinZ_c_all_SIGMAGEM_c_contamisubt_model.npz \
  --length 480 --loop 3
# 短縮別名: --contamisubt
```

同じdelay/rateセルのfrinZ複素値へ同じtarget−gain位相回転を適用すると、fluxのclean scalarと一致します。raw `.cor` はgain-reference前なので、未回転の位相角は直接比較しません。既知の位相中心天体は補正後の `(delay,rate)=(0,0)` 固定セルで評価します。全平面 `--search` の最大SNRはtrial factorを含み、SNR 5--6だけでは検出ではありません。非ゼロセルは未モデル成分、RFI、雑音最大点として別途検証します。定数位相オフセットは複素平面を一様回転するだけでdelay/rate座標を変えません。delayずれは周波数位相傾斜、rateずれは時間位相傾斜です。

## Output Files

`--uv --npz` の `observed_u_m` と `observed_v_m` は倍精度の投影座標です。`observed_elapsed_s` は最初に選んだセクターからの実経過時間、`observed_utc_hour` は日内のUTC時刻を表します。軌跡は観測の空白と日付の境界で分割されます。UVWは地心直交座標の基線を、UTCから計算したグリニッジ平均恒星時で投影しています。

With `--npz`, analysis/plot modes also write compressed self-describing NumPy sidecars (`*.npz`) containing a primitive `complex64` `data` array plus `flag`, coordinate axes and units, `fft_point`, `pp`, and array shape. Inspect or export one file with:

```bash
python3 tools/npz_open.py --npz result_bptable.npz
python3 tools/npz_open.py --npz result_bptable.npz --output --ext pdf --nofig
```

`--output` writes `result_bptable.tsv` and the selected figure format (default `png`). Analysis modes no longer emit duplicate BIN/TSV data files when the same arrays are present in requested NPZ sidecars; text summaries and model metadata remain separate. Without `--nofig`, the figure is also shown with `plt.show()`.

frinZ creates organized output directories:

```
frinZ/
├── fringe_graph/          # Delay/rate plots
│   ├── time_domain/
│   └── freq_domain/
├── fringe_output/         # Text analysis results
├── add_plot/             # Time series plots
├── cumulate/             # Cumulative SNR plots
├── bandpass_table/       # Bandpass calibration files
├── phase_reference/      # Phase reference outputs
└── cor_header/           # Header information
```

### Output File Formats

- **Text files (`.txt`)**: Analysis results with delay, rate, SNR, and statistics
- **Compressed NPZ (`.npz`)**: `--spectrum`, `--bptable`, and optional `--npz` analysis/plot arrays with axes and metadata
- **Correlation files (`.cor`)**: Calibrated or combined visibility data
- **Plot files (`.png`)**: Visualization of fringe patterns and time series

## File Naming Convention

Output files follow the pattern:
```
{station1}_{station2}_{timestamp}_{source}_{band}_len{length}s[_rfi][_bp]
```

Example: `YAMAGU32_YAMAGU34_2025001120000_3C84_x_len60s_rfi`

## Command Reference

### Required Arguments (one of)
- `--input <FILE>`: Single .cor file for analysis
- `--phase-reference <MODE> <CAL> <TARGET> [CAL_LENGTH TGT_LENGTH LOOP]`（別名 `--phsref`）: Phase referencing mode

位相参照で保存するcorの接尾辞は、ターゲットのヘッダーの観測周波数で決めます。6600–7112 MHz（両端を含む）は `_cphsref.cor`、8192–8704 MHz（両端を含む）は `_xphsref.cor` です。それ以外の周波数では `_phsref.cor` を使います。

### Time Parameters
- `--length <SECONDS>`: Integration time (default: entire file)
- `--skip <SECONDS>`: Skip time from start (default: 0)
- `--loop <COUNT>`: Number of processing loops (default: 1)
- `--cumulate <SECONDS>`: Cumulative integration length

### Search Parameters
- `--search`: Enable precise search mode
- `--iter <COUNT>`: Search iterations (default: 3)
- `--delay-window <MIN MAX>`: Delay search range (samples)
- `--rate-window <MIN MAX>`: Rate search range (Hz)
- `--delay-correct <VALUE>`: Manual delay correction (samples)
- `--rate-correct <VALUE>`: Manual rate correction (Hz)

### Analysis Options
- `--frequency`: Frequency domain analysis
- `--rfi <"MIN,MAX">`: RFI frequency ranges to exclude (MHz)
- `--rfi histogram`: derive a Rayleigh-fit RFI mask for each current integration window; histogram products are written under `frinZ/rfi/` and can be combined with numeric ranges. The strongest connected celestial component and the fringe-peak delay column/rate row are classified as celestial and excluded from the Rayleigh fit/threshold statistics; they remain visible as a cyan cross in the position map. The rate=0 frequency spectrum row is protected from the derived mask. The PNGs show all eligible cells, RFI candidates, known-celestial cells, the Rayleigh fit, and the threshold; linear/logy/logx/logxy and delay-rate imshow variants are emitted.
- `--rfi histogram count:N bins:N`: set the Rayleigh tail count and histogram bin count (defaults `count:1`, `bins:256`; larger counts lower the threshold). The options match the Zig `noise_hist` convention; selected values are recorded in the histogram TSV/NPZ. `bins:N` should be at least 2 and is useful for short integrations/small FFTs.
- `--rfi <MASK.npz>`: load `ifft_rfi_frequency_mask`/`ifft_rfi_frequency_coordinates` (frequency-rate) and `rfi_mask` (delay-rate) from a noise-histogram NPZ; matching plane cells are set to `0+0j`.
- `--bandpass <FILE>`: Apply bandpass calibration
- `--bandpass-table`: Generate bandpass table

### Output Options
- `--output`: Save text results
- `--header`: Show header information
- `--plot`: Generate fringe plots
- `--output-plane`: Save the native complex delay-rate FFT grid as TSV. Add `--freq` for the frequency-rate grid.
- `--add-plot`: Generate time series plots
- `--cross-output`: Output complex visibility data
- `--dynamic-spectrum`: Generate dynamic spectrum plots

## Performance Notes

Ordinary `.cor` fringe analysis and `--search` use exactly the selected
correlation rows for the fringe-rate FFT, including lengths such as 7800.
`--plot` and `--plot --freq` use a display grid with a default rate padding of 8.
`--rate-padding P` sets the rate grid for the figure and its plot NPZ sidecar.
The display FFT uses `next_power_of_two(rows) * P` points, including for
`P=1`. For 10 rows at 1 s per row, the default gives 16 × 8 = 128 points
at 0.0078125 Hz spacing. The integration time remains 10 s.
Fringe measurements, SNR, and `--output-plane` use the native FFT grid at every setting.

`--output-plane` saves one TSV per integration window under `frinZ/fringe_graph/`.
Each data row represents one cell in the native grid, ordered by rate and then
by delay or frequency. `--rrange` filters the exported rate axis and
`--drange` filters the exported delay axis. Both endpoints are inclusive and
refer to the coordinates written in the TSV. The columns are
`rate_hz, delay_sample, real, imag` for delay-rate and
`rate_hz, frequency_offset_mhz, frequency_hz, real, imag` for frequency-rate.
`frequency_hz` is the header observing frequency plus the plotted offset.

Large `.cor` inputs use memory mapping, and `.zst` inputs are decoded to a temporary
backing file. NPZ entries are compressed sequentially into a temporary archive
with fixed-size buffers and ZIP64 support, rather than keeping an additional
copy of each exported plane in RAM. Set `TMPDIR` to a disk directory with enough
free space for the decoded input and compressed NPZ output; avoid a RAM-backed
temporary directory for large observations. Temporary files are removed automatically.

frinZ provides significant performance improvements over the Python version:
- **Faster FFT processing** using rustfft
- **Optimized memory usage** for large datasets
- **Parallel processing** capabilities
- **Accuracy comparable** to original (within 0.1%)

The minor numerical differences (≤0.1%) compared to frinZ.py arise from:
- Different FFT library implementations (rustfft vs scipy.fft)
- Precision differences in correlation-data decoding (Rust: 7-8 digits, Python: 6 digits)
- DC component handling in FFT processing

## License

This program is licensed under the MIT License.

## Author

(c) M.AKIMOTO with Gemini in 2025/08/04

## Related Projects

- [frinZ.py](https://github.com/M-AKIMOTOO/frinZ.py) - Original Python implementation

### フリンジサーチを使わない単一点源の測定

`--measure-point L_MAS M_MAS` は、指定位置近傍の相対位置、相関振幅、時間ブロック別の統計誤差と共分散を JSON に出力します。測定対象は未分解の定常単一点源です。初期値の 0 0 は観測の位相中心を表します。

```sh
frinZ --input target.cor --imaging --measure-point 0 0
frinZ --input target.cor --fringe-rate-mapping lag:10 --measure-point 0 0
frinZ --input target.cor --in-beam --reference-cor reference.cor --measure-point 0 0
frinZ --input target.cor --imaging direct size:64 --npz
```

同時観測の基準源を指定すると、強度比と基準源からの相対位置も求めます。最後の例は w 項を含む直接合成による dirty image の作成です。[測定式、誤差の解釈と再現試験](docs/point-measurements.md) を確認してください。

## Contamination handoff NPZ

`--contamination` は可読な JSON/TXT sidecar を生成せず、圧縮された `*_contamination.npz` handoff のみを書き出します。NPZ はキー付き NumPy 配列で構成され、スキャンごとの数値を効率よく保存します。Python からは次のように読み出せます。

```python
import numpy as np
z = np.load("*_contamination.npz")
u = z["uv_u"]                 # integration-start baseline U [m], shape (1,)
v = z["uv_v"]                 # integration-start baseline V [m], shape (1,)
vis = z["frinz_complex_vis"]  # exact selected fringe cell, shape (1,)
freq = z["frequency_mhz"]     # representative frequency [MHz], shape (1,)
mjd = z["mjd"]                # integration start MJD, shape (1,)
duration = z["effective_integration_time_s"]  # data length from mjd [s]
raw_mjd = z["raw_mjd"]
raw_freq = z["raw_frequency_mhz"]
raw_vis = z["raw_visibility_real"] + 1j*z["raw_visibility_imag"]
raw_vis = raw_vis.reshape(len(raw_mjd), len(raw_freq))
```

format v2/v3/v4 の `complex_vis`、`visibility_real`、`visibility_imag` も同じ1個の複素フリンジピークです。Additional arrays include start-time `uv_w`, `du_dt_m_per_s`, `dv_dt_m_per_s`, `elapsed_s=0`, representative `wavelength_m`, `peak_delay_sample`, `peak_rate_hz`, `peak_snr`, and `peak_noise`. Scalar/header values are stored as one-element arrays (`phase_center_ra_rad`, `phase_center_dec_rad`, `observing_frequency_hz`, `effective_integration_time_s`); text metadata is available as UTF-8 byte arrays (`source_name`, `input_cor`) and the complete handoff is retained in `metadata_json`. 外部 JSON ファイルは廃止され、`flux --contamination` も NPZ のみを受け付けます。

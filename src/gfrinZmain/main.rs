use clap::Parser;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

mod fringe;
use fringe::Station;
mod global_ls;
use global_ls::{solve_antenna_phase, solve_antenna_tau_rate, BaselineSolve};
mod example;

// Reuse library modules from frinZmain
use byteorder::LittleEndian;
use frinZ::analysis::analyze_results;
use frinZ::args::Args as FrinZArgs;
use frinZ::bandpass::{apply_bandpass_correction, read_bandpass_file};
use frinZ::fft::{process_fft, process_ifft};
use frinZ::read::{read_sector_metadata, read_visibility_data};
use frinZ::rfi::parse_rfi_ranges;
use memmap2::Mmap;
use nalgebra::{DMatrix, DVector, SVD};
use std::cmp::min;
type C32 = num_complex::Complex<f32>;
use num_complex::Complex as C64;
const C_LIGHT: f64 = 299_792_458.0;

struct CorEntry {
    a: usize,
    b: usize,
    path: String,
    mmap: Mmap,
    header: frinZ::header::CorHeader,
    times: Vec<i64>,
}
// Smoothing helpers (shared by --input and --cor modes)
#[derive(PartialEq, Debug, Clone, Copy)]
enum SmoothKind {
    None,
    MA,
    SG,
}
fn parse_smooth_kind(s: &str) -> SmoothKind {
    match s.to_lowercase().as_str() {
        "ma" => SmoothKind::MA,
        "sgolay" | "sg" => SmoothKind::SG,
        _ => SmoothKind::None,
    }
}
fn smooth_ma(series: &[f64], w: usize) -> Vec<f64> {
    let n = series.len();
    let k = w / 2;
    let mut out = vec![0.0; n];
    for (i, output) in out.iter_mut().enumerate() {
        let s = i.saturating_sub(k);
        let e = min(n.saturating_sub(1), i + k);
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &value in &series[s..=e] {
            sum += value;
            cnt += 1;
        }
        *output = if cnt > 0 {
            sum / (cnt as f64)
        } else {
            series[i]
        };
    }
    out
}
fn smooth_sg(series: &[f64], w: usize, p: usize) -> Vec<f64> {
    let n = series.len();
    let mut out = vec![0.0; n];
    let m = (p + 1).max(1);
    for (i, output) in out.iter_mut().enumerate() {
        let k = w / 2;
        let l = i.saturating_sub(k);
        let r = min(n.saturating_sub(1), i + k);
        // Build normal equations for centered polynomial at x=0
        let mut ata = vec![vec![0.0f64; m]; m];
        let mut atb = vec![0.0f64; m];
        for (j, &y) in series.iter().enumerate().take(r + 1).skip(l) {
            let x = (j as isize - i as isize) as f64;
            let mut v = vec![1.0f64; m];
            for d in 1..m {
                v[d] = v[d - 1] * x;
            }
            for a in 0..m {
                atb[a] += v[a] * y;
                for b in 0..m {
                    ata[a][b] += v[a] * v[b];
                }
            }
        }
        let ata_m = DMatrix::<f64>::from_row_slice(
            m,
            m,
            &ata.iter()
                .flat_map(|r| r.iter())
                .cloned()
                .collect::<Vec<_>>(),
        );
        let atb_v = DVector::<f64>::from_row_slice(&atb);
        *output = ata_m.lu().solve(&atb_v).map_or(series[i], |coeff| coeff[0]);
    }
    out
}

fn rate_to_ss(rate_hz: f64, obs_freq_hz: f64) -> f64 {
    if obs_freq_hz.abs() < 1e-12 {
        0.0
    } else {
        rate_hz / obs_freq_hz
    }
}

fn write_json_line<W: Write + ?Sized, T: Serialize>(out: &mut W, value: &T) -> anyhow::Result<()> {
    let s = serde_json::to_string(value)?;
    out.write_all(s.as_bytes())?;
    out.write_all(b"\n")?;
    Ok(())
}

/// Validate the complete payload before indexing it. Times include the
/// nanoseconds in the sector header, including windows after a scan gap.
impl CorEntry {
    fn open(spec: &str) -> anyhow::Result<Self> {
        let mut fields = spec.splitn(3, ':');
        let a: usize = fields.next().unwrap_or("").parse()?;
        let b: usize = fields.next().unwrap_or("").parse()?;
        let path = fields
            .next()
            .ok_or_else(|| anyhow::anyhow!("expected A:B:FILE.cor"))?;
        anyhow::ensure!(
            a != b,
            "autocorrelation {a}:{b} cannot constrain station differences"
        );
        anyhow::ensure!(
            a.max(b) <= u16::MAX as usize,
            "antenna IDs must fit in baselines.bin (u16)"
        );
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cursor = std::io::Cursor::new(&mmap[..]);
        let header = frinZ::header::parse_header(&mut cursor)?;
        let count = header.number_of_sector as usize;
        anyhow::ensure!(
            count <= mmap.len().saturating_sub(256) / (128 + 4 * header.fft_point as usize),
            "truncated visibility data in {path}"
        );
        let mut times = Vec::with_capacity(count);
        for i in 0..header.number_of_sector {
            let (t, _) = read_sector_metadata(&mut cursor, &header, i)?;
            times.push(t.timestamp_nanos_opt().unwrap());
        }
        Ok(Self {
            a,
            b,
            path: path.to_string(),
            mmap,
            header,
            times,
        })
    }

    fn key(&self) -> (usize, usize) {
        (self.a.min(self.b), self.a.max(self.b))
    }
}

// Resolve shared stations first, then infer the second endpoint on
// baselines to leaf stations. A lone pair follows the supplied order.
fn station_names(entries: &[CorEntry], by_header: bool) -> anyhow::Result<BTreeMap<usize, String>> {
    let mut names = BTreeMap::new();
    for e in entries {
        let left = &e.header.station1_name;
        let right = &e.header.station2_name;
        let mut reversed = false;
        if by_header && left != right {
            for id in [e.a, e.b] {
                if let Some(other) = entries
                    .iter()
                    .find(|f| f.key() != e.key() && (f.a == id || f.b == id))
                {
                    let matches = |s: &str| {
                        other.header.station1_name == s || other.header.station2_name == s
                    };
                    anyhow::ensure!(matches(left) != matches(right),
                        "cannot identify antenna {id} from {} and {} (check IDs or use --auto-flip off)", e.path, other.path);
                    reversed = (id == e.a) != matches(left);
                    break;
                }
            }
        }
        let (a, b) = if reversed { (e.b, e.a) } else { (e.a, e.b) };
        for (id, name) in [(a, left), (b, right)] {
            if let Some(old) = names.insert(id, name.clone()) {
                anyhow::ensure!(
                    !by_header || old == *name,
                    "ambiguous header for antenna {id} ({old} / {name})"
                );
            }
        }
    }
    Ok(names)
}

struct Corrections<'a> {
    bp: Option<&'a [C32]>,
    source: Option<&'a [C32]>,
    prior: Station,
    reverse: bool,
    rfi: &'a [String],
}

fn prepare_visibilities(
    vis: &mut [C32],
    e: &CorEntry,
    times: &[f64],
    corrections: Corrections<'_>,
) -> anyhow::Result<()> {
    let Corrections {
        bp,
        source,
        prior,
        reverse,
        rfi,
    } = corrections;
    let channels = e.header.fft_point as usize / 2;
    let df = e.header.sampling_speed as f64 / e.header.fft_point as f64;
    let flags = parse_rfi_ranges(rfi, (df / 1e6) as f32)?;
    // Use the same gains as frinZ, before either FFT or the S3 evaluator.
    let mut gains = ndarray::Array2::from_elem((channels, 1), C32::new(1.0, 0.0));
    if let Some(bp) = bp {
        anyhow::ensure!(
            bp.len() == channels,
            "bandpass length mismatch for {}",
            e.path
        );
        apply_bandpass_correction(&mut gains, bp);
    }
    gains[[0, 0]] = C32::default();
    for (lo, hi) in flags {
        for k in lo..=hi.min(channels - 1) {
            gains[[k, 0]] = C32::default();
        }
    }
    let step = num_complex::Complex64::from_polar(1.0, -std::f64::consts::TAU * df * prior.tau_s);
    for (r, row) in vis.chunks_exact_mut(channels).enumerate() {
        let mut rot = num_complex::Complex64::from_polar(1.0, -prior.phase(times[r], 0.0));
        for (k, z) in row.iter_mut().enumerate() {
            *z *= gains[[k, 0]];
            if reverse {
                *z = z.conj();
            }
            if let Some(source) = source {
                let model = source[r * channels + k];
                let norm = model.norm();
                if norm > 0.0 && norm.is_finite() {
                    *z *= model.conj() / norm;
                } else {
                    *z = C32::default();
                }
            }
            *z *= C32::new(rot.re as f32, rot.im as f32);
            rot *= step;
        }
    }
    Ok(())
}

fn mean_phase(vis: &[C32], channels: usize, df: f64, times: &[f64], bl: Station) -> f64 {
    let mut acc = num_complex::Complex64::default();
    let step = num_complex::Complex64::from_polar(1.0, -std::f64::consts::TAU * df * bl.tau_s);
    for (&t, row) in times.iter().zip(vis.chunks_exact(channels)) {
        let mut rot = num_complex::Complex64::from_polar(1.0, -bl.phase(t, 0.0));
        for &z in row {
            acc += num_complex::Complex64::new(z.re.into(), z.im.into()) * rot;
            rot *= step;
        }
    }
    acc.arg()
}

fn compute_uv_for_pair(
    entries: &[CorEntry],
    ant_names: &BTreeMap<usize, String>,
    a: usize,
    b: usize,
    t: chrono::DateTime<chrono::Utc>,
) -> Option<(f64, f64)> {
    let e = entries
        .iter()
        .find(|e| (e.a == a && e.b == b) || (e.a == b && e.b == a))?;
    let h = &e.header;
    let lam = C_LIGHT / h.observing_frequency;
    // GMST approximation
    let jd = frinZ::utils::mjd_cal(t) + 2400000.5;
    let gmst = astro::time::mn_sidr(jd);
    let rot = |x: f64, y: f64, z: f64| -> (f64, f64, f64) {
        let cg = gmst.cos();
        let sg = gmst.sin();
        (cg * x - sg * y, sg * x + cg * y, z)
    };
    // Source basis
    let ra = h.source_position_ra;
    let dec = h.source_position_dec;
    let ex = (-ra.sin(), ra.cos(), 0.0);
    let ey = (-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos());
    let dot = |b: (f64, f64, f64), e: (f64, f64, f64)| b.0 * e.0 + b.1 * e.1 + b.2 * e.2;
    // Determine baseline vector in ECEF for (a->b)
    let mut bx = h.station2_position[0] - h.station1_position[0];
    let mut by = h.station2_position[1] - h.station1_position[1];
    let mut bz = h.station2_position[2] - h.station1_position[2];
    if ant_names.get(&a) != Some(&h.station1_name) {
        bx = -bx;
        by = -by;
        bz = -bz;
    }
    let r = rot(bx, by, bz);
    let u = dot(r, ex) / lam;
    let v = dot(r, ey) / lam;
    Some((u, v))
}

#[derive(Parser, Debug)]
#[command(
    name = "gfrinZ",
    version,
    author = "Masanori AKIMOTO  <masanori.akimoto.ac@gmail.com>",
    about = "VLBI グローバル・フリンジフィッティング (Schwab & Cotton 1983)",
    override_usage = "gfrinZ --cor A:B:FILE.cor ... [OPTIONS]\n       gfrinZ --input BASELINES.jsonl [OPTIONS]\n       gfrinZ --example",
    before_long_help = "基準局に対する各局の位相・遅延・フリンジレートを求めます。\n--cor は直接経路と他局経由の位相を合成して2次元FFTで初期値を探索し、\n全基線の時刻・周波数ごとの位相を使って式(12)の S3 を修正Newton法で最小化します。\n--input は基線推定値を線形最小二乗で集約するモードです。",
    arg_required_else_help = true,
    after_help = "詳細は --help、解析手順と応用例は --example を参照してください。",
    after_long_help = r#"実行例
  gfrinZ --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor --reference 0 --length 10 --pretty
  gfrinZ --cor 0:1:AB.cor 1:2:BC.cor --length 30 --dump-baseline --output fit.jsonl
  gfrinZ --cor 0:1:AB.cor --delay-window -64 64 --rate-window -0.1 0.1 --global-only
  gfrinZ --input baselines.jsonl --reference 0 --pretty

観測条件と符号
  各窓で全基線のセクタ開始時刻と観測周波数原点を揃えてください。
  チャンネル間隔は最小間隔の整数倍に対応します。チャンネル0と振幅0の点は除外します。
  基準局まで有効な基線でつながり、複数の時刻と周波数で観測されている必要があります。
  窓の先頭を t=0、チャンネル0を f=0 とし、A:B の局差を ψA − ψB とします。
  ψ(t,f) = phase_rad + 2π (rate_hz × t + tau_s × f)

--cor の出力
  既定は1窓1行の JSONL。phase_rad [rad]、tau_s [s]、rate_hz [Hz] は局番号順です。
  global_fit の initial_mean_s3 と mean_s3 は初期・最終の S3 を重みの合計で割った値です。
  converged は数値計算の収束を示します。弱い信号では窓長や基準局を変えて安定性も確認してください。
  バイナリは solutions.bin（遅延・レート）、phases.bin（位相）、baselines.bin（基線ピーク）です。

--input の入力例（1行1基線）
  {"a":0,"b":1,"tau_s":1.2e-8,"rate_hz":-0.015,"phase_deg":30,"snr":15,"t_idx":0}
  必須項目は a, b, tau_s, rate_hz。重みは指定値、分散の逆数、SNR²、1の順に優先します。
  局モデルや天体モデルを使う例は gfrinZ --example で確認できます。"#
)]
struct Cli {
    /// 局数。省略時は最大局番号 + 1。局番号は0からの連番を推奨します。
    #[arg(long, help_heading = "入力と基準局", display_order = 3)]
    antennas: Option<usize>,

    /// 基準局の番号。位相・遅延・レートの原点になります。
    #[arg(
        long,
        default_value_t = 0,
        help_heading = "入力と基準局",
        display_order = 4
    )]
    reference: usize,

    /// 基線解の JSONL を読み、同じ t_idx の行をまとめます。FFTと S3 の反復は行いません。
    #[arg(long, conflicts_with_all = ["cor", "global_only", "source_model", "antenna_weight", "model"], help_heading = "入力と基準局", display_order = 2)]
    input: Option<PathBuf>,

    /// 標準出力の代わりに結果を書き込むファイル。既存の内容は上書きします。
    #[arg(long, help_heading = "出力と診断", display_order = 26)]
    output: Option<PathBuf>,

    /// 観測データを局番号A、局番号B、ファイル名の順に指定します。複数基線を列挙できます。
    #[arg(long, num_args = 1.., value_name = "A:B:CORPATH", help_heading = "入力と基準局", display_order = 1)]
    cor: Vec<String>,

    /// 基線ごとの複素天体モデル。観測と同じ時刻・周波数格子の .cor を指定します。省略した基線には位相中心の単位点源を使います。
    #[arg(long, num_args = 1.., value_name = "A:B:MODEL.cor", help_heading = "モデル・補正・重み（--cor）", display_order = 15)]
    source_model: Vec<String>,

    /// 正の局重み（既定1）。各点の S3 の重みは両局の重みの積 × 天体モデル振幅の二乗です。例 0:1 1:0.8
    #[arg(long, num_args = 1.., value_name = "ID:WEIGHT", help_heading = "モデル・補正・重み（--cor）", display_order = 17)]
    antenna_weight: Vec<String>,

    /// 窓ごとの修正Newton法の最大更新回数。未収束の場合も解を出力し、警告します。
    #[arg(
        long,
        default_value_t = 30,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 14
    )]
    max_iter: usize,

    // 以下は .cor 入力時は不要。レガシー互換用に受けるが未指定でOK。
    #[arg(long, hide = true)]
    fft: Option<i32>,
    #[arg(long, hide = true)]
    fs: Option<i32>,
    #[arg(long, hide = true)]
    pp: Option<i32>,
    #[arg(long, hide = true)]
    ts: Option<f32>,

    /// 時間軸のゼロパディング倍率。1、2、4、8から選びます。大きくすると探索格子が細かくなります。
    #[arg(long, default_value_t = frinZ::args::DEFAULT_RATE_PADDING, help_heading = "時間窓とグローバル探索（--cor）", display_order = 11)]
    rate_padding: u32,

    /// FFTピーク探索を行います（既定で有効）。
    #[arg(
        long,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 9
    )]
    search: bool,

    /// 初期遅延とレートを0にして反復します。既知の局解を --model で与える場合に使えます。
    #[arg(
        long,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 10
    )]
    no_search: bool,

    /// 基準局に対する初期遅延の探索範囲 [最大サンプリング速度でのサンプル数]。反復解は制限しません。
    #[arg(long, num_args = 2, value_names = ["MIN","MAX"], allow_negative_numbers = true, help_heading = "時間窓とグローバル探索（--cor）", display_order = 12)]
    delay_window: Vec<f32>,

    /// 基準局に対する初期レートの探索範囲 [Hz]。負の値も指定できます。反復解は制限しません。
    #[arg(long, num_args = 2, value_names = ["MIN","MAX"], allow_negative_numbers = true, help_heading = "時間窓とグローバル探索（--cor）", display_order = 13)]
    rate_window: Vec<f32>,

    /// 窓長 [秒]。セクタ数に切り上げます。0 はスキップ後の全基線に共通する残り全体です。
    #[arg(
        long,
        default_value_t = 0,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 6
    )]
    length: i32,

    /// 冒頭で読み飛ばす時間 [秒]。最も近いセクタ境界に丸めます。
    #[arg(
        long,
        default_value_t = 0,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 7
    )]
    skip: i32,

    /// 解析する窓数の上限。0 は最後まで完全に収まる全窓を使います。
    #[arg(
        long,
        default_value_t = 0,
        help_heading = "時間窓とグローバル探索（--cor）",
        display_order = 8
    )]
    r#loop: i32,

    // 完全同期前提: 整列オプションは廃止（常に同一セクタindexで読み、時刻不一致はエラー）
    /// 除外するベースバンド周波数範囲 [整数MHz]。例 --rfi 100,120 400,500
    #[arg(long, num_args = 1.., value_name = "MIN,MAX", help_heading = "モデル・補正・重み（--cor）", display_order = 18)]
    rfi: Vec<String>,

    /// 全基線共通の複素バンドパス（.bin または .npz）。長さはFFT点数の半分です。
    #[arg(long, help_heading = "モデル・補正・重み（--cor）", display_order = 19)]
    bandpass: Option<PathBuf>,

    /// 共通指定より優先する基線別の補正。局番号または局名で指定します。例 --bandpass-bl 0-1:AB.bin
    #[arg(long, num_args = 1.., value_name = "PAIR:FILE", help_heading = "モデル・補正・重み（--cor）", display_order = 20)]
    bandpass_bl: Vec<String>,

    /// 平滑化前の JSONL または表に、比較用の独立基線ピークとSNRを追加します。
    #[arg(long, help_heading = "出力と診断", display_order = 30)]
    dump_baseline: bool,

    /// 基線診断とロバスト処理で SNR² に帯域幅と最大帯域幅の比の二乗を掛けます。
    #[arg(long, help_heading = "モデル・補正・重み（--cor）", display_order = 24)]
    bw_weight: bool,

    /// 基線診断とロバスト処理で帯域幅・積分時間・SNRによる近似逆分散を使います。--bw-weight より優先します。
    #[arg(long, help_heading = "モデル・補正・重み（--cor）", display_order = 25)]
    crlb_weight: bool,

    /// 独立ピークと局差のずれが大きい基線の重みを下げます。省略時は再重み付けを行いません。
    #[arg(long, value_parser = ["huber","tukey"], help_heading = "モデル・補正・重み（--cor）", display_order = 21)]
    robust: Option<String>,

    /// ロバスト係数。既定は huber で1.345、tukey で4.685です。
    #[arg(long, help_heading = "モデル・補正・重み（--cor）", display_order = 22)]
    robust_c: Option<f64>,

    /// 基線の再重み付け回数。S3 の反復回数は --max-iter で指定します。
    #[arg(
        long,
        default_value_t = 2,
        help_heading = "モデル・補正・重み（--cor）",
        display_order = 23
    )]
    robust_iters: usize,

    /// モデル指定、補正、出力の読み方を含む日本語の使用例を表示して終了します。
    #[arg(long, help_heading = "出力と診断", display_order = 35)]
    example: bool,

    /// 1窓1行の簡易テキストを出力します。
    #[arg(long, help_heading = "出力と診断", display_order = 28)]
    plain: bool,

    /// 局解を表形式で表示します。--plain より優先します。
    #[arg(long, help_heading = "出力と診断", display_order = 27)]
    pretty: bool,

    /// 基線 JSON の phase_deg_peak に使う位相。delay または frequency。局の位相解には影響しません。
    #[arg(
        long,
        default_value = "delay",
        help_heading = "出力と診断",
        display_order = 31
    )]
    phase_kind: String,

    /// 最初の1窓の基線ピークと局解を表で表示します。平滑化とバイナリ保存は行いません。
    #[arg(long, help_heading = "出力と診断", display_order = 29)]
    global_only: bool,

    /// header は複数基線の局名から逆順を検出し、複素共役を取ります。off と互換用の triangle は指定順を使います。単一基線はファイルの局順で指定してください。
    #[arg(long, default_value = "header", value_parser = ["header","off","triangle"], help_heading = "入力と基準局", display_order = 5)]
    auto_flip: String,

    /// バイナリ保存先。既定は最初の .cor と同じディレクトリ内の gfrinZ/ です。
    #[arg(long, help_heading = "出力と診断", display_order = 33)]
    out_dir: Option<PathBuf>,

    /// --cor の標準出力を抑制します。--output で指定したファイルには書き込みます。
    #[arg(long, help_heading = "出力と診断", display_order = 34)]
    no_stdout: bool,

    /// 局の既知解を事前に除き、推定後に加算します。JSONL に tau_s[]、rate_hz[]、任意で phase_rad[] と t_idx を指定します。
    #[arg(long, help_heading = "モデル・補正・重み（--cor）", display_order = 16)]
    model: Option<PathBuf>,

    /// クロージャー位相の絶対値が大きい三角形の表示件数。0 は一覧を省略します。
    #[arg(
        long,
        default_value_t = 0,
        help_heading = "出力と診断",
        display_order = 32
    )]
    closure_top: usize,

    /// 窓ごとの遅延とレートを平滑化します。none は無効、ma は移動平均、sgolay は局所多項式です。
    #[arg(
        long,
        default_value = "none",
        help_heading = "平滑化と構造診断",
        display_order = 36
    )]
    smooth: String,

    /// 平滑化に使う窓の個数。奇数を推奨します。
    #[arg(
        long,
        default_value_t = 5,
        help_heading = "平滑化と構造診断",
        display_order = 37
    )]
    smooth_len: usize,

    /// Savitzky–Golay 平滑化の多項式次数。
    #[arg(
        long,
        default_value_t = 2,
        help_heading = "平滑化と構造診断",
        display_order = 38
    )]
    smooth_poly: usize,

    /// --cor の平滑化時に smooth または both で solutions_smooth.bin を追加保存します。元の解は常に保存します。
    #[arg(
        long,
        default_value = "raw",
        help_heading = "平滑化と構造診断",
        display_order = 39
    )]
    smooth_output: String,

    /// 3局の --pretty で double を指定すると、クロージャー位相から二点源構造を推定します。
    #[arg(
        long,
        default_value = "none",
        help_heading = "平滑化と構造診断",
        display_order = 40
    )]
    fit_model: String,

    /// 二点源モデルの各軸の探索半幅 [mas]。
    #[arg(
        long,
        default_value_t = 50.0,
        help_heading = "平滑化と構造診断",
        display_order = 41
    )]
    fit_range_mas: f64,

    /// 二点源モデルの各軸の探索点数（最小3）。
    #[arg(
        long,
        default_value_t = 9,
        help_heading = "平滑化と構造診断",
        display_order = 42
    )]
    fit_grid: usize,

    /// jet モデルの点数（将来用）
    #[arg(long, default_value_t = 3, hide = true)]
    fit_jet_k: usize,

    /// 冗長基線判定: 相対差のしきい値（|Δ(u,v)|/max(|(u,v)|) < redundant_rel）
    #[arg(long, default_value_t = 0.02, hide = true)]
    redundant_rel: f64,

    /// 冗長基線判定: 方向一致閾値（cosθ > redundant_cos）
    #[arg(long, default_value_t = 0.999, hide = true)]
    redundant_cos: f64,

    /// 冗長基線の組を局名で指定します。例 YAMAGU32-HITACH32:YAMAGU34-HITACH32
    #[arg(long, num_args = 0.., value_name = "A-B:C-D", help_heading = "平滑化と構造診断", display_order = 43)]
    redundant_fixed: Vec<String>,

    // Kept for old invocations. The fit always uses the native channel grids.
    #[arg(long, hide = true)]
    rebin_to_min_fft: bool,
}

#[derive(Debug, Deserialize)]
struct BaselineRecord {
    a: usize,
    b: usize,
    tau_s: f64,
    rate_hz: f64,
    #[serde(default)]
    sigma_tau_s: Option<f64>,
    #[serde(default)]
    sigma_rate_hz: Option<f64>,
    #[serde(default)]
    phase_rad: Option<f64>,
    #[serde(default)]
    phase_deg: Option<f64>,
    #[serde(default)]
    sigma_phase_rad: Option<f64>,
    #[serde(default)]
    w_tau: Option<f64>,
    #[serde(default)]
    w_rate: Option<f64>,
    #[serde(default)]
    w_phase: Option<f64>,
    #[serde(default)]
    snr: Option<f64>,
    #[serde(default)]
    t_idx: Option<i64>,
}

fn weight_from(rec_w: Option<f64>, rec_sigma: Option<f64>, rec_snr: Option<f64>) -> f64 {
    if let Some(w) = rec_w {
        return w.max(1e-20);
    }
    if let Some(s) = rec_sigma {
        return (1.0 / (s * s)).max(1e-20);
    }
    if let Some(snr) = rec_snr {
        return (snr * snr).max(1e-20);
    }
    1.0
}
fn phase_from(rec_rad: Option<f64>, rec_deg: Option<f64>) -> Option<f64> {
    if let Some(p) = rec_rad {
        return Some(p);
    }
    if let Some(d) = rec_deg {
        return Some(d.to_radians());
    }
    None
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    if cli.example {
        example::print_examples();
        return Ok(());
    }

    let search_enabled = !cli.no_search;

    // Mode 1: Aggregator from JSONL (--input)
    if let Some(inp) = &cli.input {
        let infile = File::open(inp)?;
        let reader = BufReader::new(infile);

        // group by t_idx if present
        let mut groups: BTreeMap<i64, Vec<BaselineSolve>> = BTreeMap::new();
        let mut default_group: Vec<BaselineSolve> = Vec::new();

        for (lineno, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: BaselineRecord = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(e) => {
                    anyhow::bail!(
                        "Failed to parse JSON at line {}: {}\nline: {}",
                        lineno + 1,
                        e,
                        line
                    );
                }
            };
            anyhow::ensure!(
                rec.a != rec.b
                    && rec.a.max(rec.b) <= u16::MAX as usize
                    && cli.antennas.is_none_or(|n| rec.a.max(rec.b) < n),
                "invalid antenna IDs at line {}",
                lineno + 1
            );
            let w_tau = weight_from(rec.w_tau, rec.sigma_tau_s, rec.snr);
            let w_rate = weight_from(rec.w_rate, rec.sigma_rate_hz, rec.snr);
            let phase_opt = phase_from(rec.phase_rad, rec.phase_deg);
            let mut w_phase = weight_from(rec.w_phase, rec.sigma_phase_rad, rec.snr);
            if phase_opt.is_none() {
                w_phase = 0.0;
            }
            let s = BaselineSolve {
                a: rec.a,
                b: rec.b,
                tau_s: rec.tau_s,
                rate_hz: rec.rate_hz,
                w_tau,
                w_rate,
                phase_rad: phase_opt.unwrap_or(0.0),
                w_phase,
            };
            if let Some(t) = rec.t_idx {
                groups.entry(t).or_default().push(s);
            } else {
                default_group.push(s);
            }
        }

        let mut out: Box<dyn Write> = if let Some(p) = cli.output.as_ref() {
            Box::new(File::create(p)?)
        } else {
            Box::new(io::stdout())
        };

        // Decide global antenna count for consistent smoothing across windows
        let num_ant_global = if let Some(n) = cli.antennas {
            anyhow::ensure!(n <= u16::MAX as usize + 1, "invalid antenna count");
            n
        } else {
            let mut mx = 0usize;
            for s in &default_group {
                mx = mx.max(s.a.max(s.b));
            }
            for vecs in groups.values() {
                for s in vecs {
                    mx = mx.max(s.a.max(s.b));
                }
            }
            mx + 1
        };
        anyhow::ensure!(
            cli.reference < num_ant_global,
            "reference outside antenna array"
        );
        // Handle default_group (no t_idx)
        if !default_group.is_empty() {
            let sol = solve_antenna_tau_rate(num_ant_global, cli.reference, &default_group);
            if cli.pretty {
                let phi = solve_antenna_phase(num_ant_global, cli.reference, &default_group);
                writeln!(out, "t_idx={} (no time) len_s=n/a", 0)?;
                writeln!(
                    out,
                    "Antennas: 0..{} (ref={})",
                    num_ant_global - 1,
                    cli.reference
                )?;
                writeln!(
                    out,
                    "idx  name                tau [s]         rate [Hz]       phase [deg]"
                )?;
                writeln!(
                    out,
                    "---- ------------------- --------------- --------------- ---------------"
                )?;
                for (ant, &phase) in phi.iter().enumerate().take(num_ant_global) {
                    let mark = if ant == cli.reference { " (ref)" } else { "" };
                    writeln!(
                        out,
                        "{:<4}{:<19}{:>15.6} {:>15.6} {:>15.3}",
                        ant,
                        format!("{}{}", "ANT", mark),
                        sol.tau_s[ant],
                        sol.rate_hz[ant],
                        phase.to_degrees()
                    )?;
                }
            } else if cli.plain {
                let tau_str = sol
                    .tau_s
                    .iter()
                    .map(|v| format!("{:.9e}", v))
                    .collect::<Vec<_>>()
                    .join(",");
                let rate_str = sol
                    .rate_hz
                    .iter()
                    .map(|v| format!("{:.9e}", v))
                    .collect::<Vec<_>>()
                    .join(",");
                writeln!(out, "tau_s=[{}] rate_hz=[{}]", tau_str, rate_str)?;
            } else {
                if !cli.pretty {
                    write_json_line(
                        &mut *out,
                        &serde_json::json!({
                            "tau_s": sol.tau_s,
                            "rate_hz": sol.rate_hz
                        }),
                    )?;
                }
            }
        }

        // Solve per t_idx and optionally smooth
        let smooth_kind = parse_smooth_kind(&cli.smooth);
        let mut raw_series: Vec<(i64, Vec<f64>, Vec<f64>)> = Vec::new(); // (t_idx, tau[num_ant], rate[num_ant])
        for (t, vecs) in &groups {
            let sol = solve_antenna_tau_rate(num_ant_global, cli.reference, vecs);
            raw_series.push((*t, sol.tau_s, sol.rate_hz));
        }
        // Already sorted by BTreeMap order
        if smooth_kind == SmoothKind::None {
            for (t, tau, rate) in raw_series {
                if cli.pretty {
                    let phi =
                        solve_antenna_phase(num_ant_global, cli.reference, groups.get(&t).unwrap());
                    writeln!(out, "t_idx={} len_s=n/a", t)?;
                    writeln!(
                        out,
                        "Antennas: 0..{} (ref={})",
                        num_ant_global - 1,
                        cli.reference
                    )?;
                    writeln!(
                        out,
                        "idx  name                tau [s]         rate [Hz]       phase [deg]"
                    )?;
                    writeln!(
                        out,
                        "---- ------------------- --------------- --------------- ---------------"
                    )?;
                    for ant in 0..num_ant_global {
                        let mark = if ant == cli.reference { " (ref)" } else { "" };
                        writeln!(
                            out,
                            "{:<4}{:<19}{:>15.6} {:>15.6} {:>15.3}",
                            ant,
                            format!("{}{}", "ANT", mark),
                            tau[ant],
                            rate[ant],
                            phi[ant].to_degrees()
                        )?;
                    }
                } else if cli.plain {
                    let tau_str = tau
                        .iter()
                        .map(|v| format!("{:.9e}", v))
                        .collect::<Vec<_>>()
                        .join(",");
                    let rate_str = rate
                        .iter()
                        .map(|v| format!("{:.9e}", v))
                        .collect::<Vec<_>>()
                        .join(",");
                    writeln!(
                        out,
                        "t_idx={} tau_s=[{}] rate_hz=[{}]",
                        t, tau_str, rate_str
                    )?;
                } else {
                    if !cli.pretty {
                        write_json_line(
                            &mut *out,
                            &serde_json::json!({
                                "t_idx": t,
                                "tau_s": tau,
                                "rate_hz": rate
                            }),
                        )?;
                    }
                }
            }
            return Ok(());
        }
        // Apply smoothing across windows per antenna
        let wlen = cli.smooth_len.max(1);
        let poly = cli.smooth_poly.max(0);
        let win_n = raw_series.len();
        if win_n == 0 {
            return Ok(());
        }
        let mut smoothed: Vec<(i64, Vec<f64>, Vec<f64>)> = raw_series.clone();
        for ant in 0..num_ant_global {
            let tau_series: Vec<f64> = raw_series.iter().map(|(_, t, _)| t[ant]).collect();
            let rate_series: Vec<f64> = raw_series.iter().map(|(_, _, r)| r[ant]).collect();
            let tau_s = match smooth_kind {
                SmoothKind::MA => smooth_ma(&tau_series, wlen),
                SmoothKind::SG => smooth_sg(&tau_series, wlen, poly),
                SmoothKind::None => tau_series,
            };
            let rate_s = match smooth_kind {
                SmoothKind::MA => smooth_ma(&rate_series, wlen),
                SmoothKind::SG => smooth_sg(&rate_series, wlen, poly),
                SmoothKind::None => rate_series,
            };
            for i in 0..win_n {
                smoothed[i].1[ant] = tau_s[i];
                smoothed[i].2[ant] = rate_s[i];
            }
        }
        // Output: pretty prints smoothed, and shows delta summary vs RAW
        for ((t, tau_raw, rate_raw), (_t2, tau_sm, rate_sm)) in
            raw_series.into_iter().zip(smoothed.into_iter())
        {
            if cli.pretty {
                // delta summary
                let mut max_dt_s = 0.0f64;
                let mut max_dr_hz = 0.0f64;
                for ant in 0..num_ant_global {
                    max_dt_s = max_dt_s.max((tau_sm[ant] - tau_raw[ant]).abs());
                    max_dr_hz = max_dr_hz.max((rate_sm[ant] - rate_raw[ant]).abs());
                }
                writeln!(
                    out,
                    "t_idx={} len_s=n/a (smoothed; |delta|max: tau={:.3e} s, rate={:.3e} Hz)",
                    t, max_dt_s, max_dr_hz
                )?;
                writeln!(out, "idx  name                tau [s]         rate [Hz]")?;
                writeln!(
                    out,
                    "---- ------------------- --------------- ---------------"
                )?;
                for ant in 0..num_ant_global {
                    let mark = if ant == cli.reference { " (ref)" } else { "" };
                    writeln!(
                        out,
                        "{:<4}{:<19}{:>15.6} {:>15.6}",
                        ant,
                        format!("{}{}", "ANT", mark),
                        tau_sm[ant],
                        rate_sm[ant]
                    )?;
                }
            } else if cli.plain {
                let tau_str = tau_sm
                    .iter()
                    .map(|v| format!("{:.9e}", v))
                    .collect::<Vec<_>>()
                    .join(",");
                let rate_str = rate_sm
                    .iter()
                    .map(|v| format!("{:.9e}", v))
                    .collect::<Vec<_>>()
                    .join(",");
                writeln!(
                    out,
                    "t_idx={} tau_s=[{}] rate_hz=[{}] (smoothed)",
                    t, tau_str, rate_str
                )?;
            } else {
                write_json_line(
                    &mut *out,
                    &serde_json::json!({
                        "t_idx": t,
                        "tau_s": tau_sm,
                        "rate_hz": rate_sm,
                        "smoothed": true
                    }),
                )?;
            }
        }
        return Ok(());
    }

    // Mode 2: Global FFT + phase-only visibility fit (--cor A:B:AB.cor ...)
    if cli.cor.is_empty() {
        anyhow::bail!("--input か --cor A:B:/path/to/AB.cor のどちらかを指定してください");
    }

    anyhow::ensure!(
        matches!(cli.rate_padding, 1 | 2 | 4 | 8),
        "--rate-padding must be 1, 2, 4 or 8"
    );
    anyhow::ensure!(
        cli.max_iter > 0 && cli.length >= 0 && cli.skip >= 0,
        "invalid iteration or time range"
    );
    anyhow::ensure!(
        cli.delay_window
            .iter()
            .chain(&cli.rate_window)
            .all(|x| x.is_finite()),
        "non-finite search limits"
    );
    anyhow::ensure!(
        cli.rfi.iter().all(|s| s.contains(',')),
        "--rfi expects MIN,MAX in MHz"
    );
    let args = FrinZArgs {
        rate_padding: cli.rate_padding,
        search: if search_enabled {
            vec!["peak".to_owned()]
        } else {
            Vec::new()
        },
        ..Default::default()
    };
    let entries: Vec<_> = cli
        .cor
        .iter()
        .map(|s| CorEntry::open(s))
        .collect::<anyhow::Result<_>>()?;
    let mut pairs = BTreeSet::new();
    let mut ants_set = BTreeSet::new();
    let first = &entries[0];
    let (_, ts) = read_sector_metadata(&mut io::Cursor::new(&first.mmap[..]), &first.header, 0)?;
    let obs_freq_hz = first.header.observing_frequency;
    for e in &entries {
        anyhow::ensure!(pairs.insert(e.key()), "duplicate baseline {}:{}", e.a, e.b);
        ants_set.extend([e.a, e.b]);
        anyhow::ensure!(
            (e.header.observing_frequency - obs_freq_hz).abs() < 1.0,
            "global fitting requires a common frequency origin ({})",
            e.path
        );
    }
    let pp = entries
        .iter()
        .map(|e| e.header.number_of_sector)
        .min()
        .unwrap();
    let ant_names = station_names(&entries, cli.auto_flip.eq_ignore_ascii_case("header"))?;
    let mut sources = BTreeMap::new();
    for spec in &cli.source_model {
        let model = CorEntry::open(spec)?;
        let Some(obs) = entries.iter().find(|e| e.key() == model.key()) else {
            anyhow::bail!("no observed baseline matches source model {spec}");
        };
        anyhow::ensure!(
            obs.header.fft_point == model.header.fft_point
                && obs.header.sampling_speed == model.header.sampling_speed
                && (obs.header.observing_frequency - model.header.observing_frequency).abs() < 1.0
                && model.times == obs.times,
            "source model grid mismatch for {spec}"
        );
        anyhow::ensure!(
            sources.insert(model.key(), model).is_none(),
            "duplicate source model {spec}"
        );
    }

    if obs_freq_hz <= 0.0 {
        eprintln!("#WARN: observing_frequency が 0 Hz なので rate の s/s 変換をスキップします");
    }

    let mut bp_map: std::collections::HashMap<(usize, usize), Vec<num_complex::Complex<f32>>> =
        std::collections::HashMap::new();
    // 基線別バンドパスの読み込み（局名またはIDで指定可）
    if !cli.bandpass_bl.is_empty() {
        // 局名->ID の逆引きを用意
        let mut name_to_id: BTreeMap<String, usize> = BTreeMap::new();
        for (id, name) in &ant_names {
            name_to_id.insert(name.clone(), *id);
        }
        for spec in &cli.bandpass_bl {
            if let Some((pair, fpath)) = spec.split_once(':') {
                let pair = pair.trim();
                let fpath = fpath.trim();
                let parse_pair = |s: &str| -> Option<(usize, usize)> {
                    if let Some((x, y)) = s.split_once('-') {
                        let xx = x.trim();
                        let yy = y.trim();
                        let a = xx
                            .parse::<usize>()
                            .ok()
                            .or_else(|| name_to_id.get(xx).cloned());
                        let b = yy
                            .parse::<usize>()
                            .ok()
                            .or_else(|| name_to_id.get(yy).cloned());
                        if let (Some(ai), Some(bi)) = (a, b) {
                            Some((ai, bi))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some((a, b)) = parse_pair(pair) {
                    let key = (a.min(b), a.max(b));
                    anyhow::ensure!(pairs.contains(&key), "unknown bandpass baseline {pair}");
                    bp_map.insert(key, read_bandpass_file(std::path::Path::new(fpath))?);
                } else {
                    anyhow::bail!("invalid --bandpass-bl pair {spec}");
                }
            } else {
                anyhow::bail!("expected --bandpass-bl A-B:FILE, received {spec}");
            }
        }
    }

    // アンテナ数の自動推定（未指定時）
    let auto_antennas = if ants_set.is_empty() {
        0
    } else {
        (*ants_set.iter().max().unwrap() + 1).max(ants_set.len())
    };
    let num_ant = cli.antennas.unwrap_or(auto_antennas);
    if num_ant == 0 {
        anyhow::bail!("アンテナ数を特定できません (--antennas を指定するか、--cor のアンテナIDを確認してください)");
    }
    if cli.reference >= num_ant {
        anyhow::bail!(
            "reference must be < antennas (ref={}, antennas={})",
            cli.reference,
            num_ant
        );
    }

    // 時系列ウィンドウの設定（秒→セクタ）
    anyhow::ensure!(
        num_ant >= auto_antennas,
        "--antennas is smaller than an input antenna ID"
    );
    anyhow::ensure!(
        num_ant <= u16::MAX as usize + 1,
        "too many antennas for baselines.bin"
    );
    let mut antenna_weights = vec![1.0; num_ant];
    for spec in &cli.antenna_weight {
        let (id, w) = spec
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("expected ID:WEIGHT"))?;
        let id = id.parse::<usize>()?;
        let w = w.parse::<f64>()?;
        anyhow::ensure!(
            ants_set.contains(&id) && w.is_finite() && w > 0.0,
            "invalid antenna weight {spec}"
        );
        antenna_weights[id] = w;
    }
    let length_sec = cli.length;
    let skip_sec = cli.skip;
    let skip_sectors = ((skip_sec as f32) / ts).round() as i32;
    let length_sectors = if length_sec == 0 {
        pp - skip_sectors
    } else {
        ((length_sec as f32) / ts).ceil() as i32
    };
    anyhow::ensure!(
        length_sectors >= 2 && pp - skip_sectors >= length_sectors,
        "global fringe fitting needs at least two sectors in a complete window"
    );
    let max_loops = (pp - skip_sectors) / length_sectors;
    let loop_count = if cli.global_only {
        1
    } else if cli.r#loop <= 0 {
        max_loops
    } else {
        cli.r#loop.min(max_loops)
    };

    // 事前に（もし指定があれば）バンドパスを読み込む（全基線共通 / 基線別）
    let bp_data_all = cli
        .bandpass
        .as_deref()
        .map(read_bandpass_file)
        .transpose()?;

    if !cli.no_stdout {
        eprintln!("# global FFT + S3: ref={} antennas={} baselines={} windows={} sectors/window={} interval={}s",
            cli.reference, ants_set.len(), entries.len(), loop_count, length_sectors, ts);
    }

    let mut out: Box<dyn Write> = if let Some(p) = cli.output.as_ref() {
        Box::new(File::create(p)?)
    } else {
        Box::new(io::stdout())
    };

    // バイナリ出力（solutions.bin, baselines.bin）準備
    let out_dir = cli.out_dir.clone().unwrap_or_else(|| {
        if !cli.cor.is_empty() {
            let first_cor_path = cli.cor[0].splitn(3, ':').last().unwrap_or(".");
            PathBuf::from(first_cor_path)
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("gfrinZ")
        } else if let Some(input_path) = &cli.input {
            input_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("gfrinZ")
        } else {
            PathBuf::from("gfrinZ_out") // Fallback
        }
    });
    let binary = |name: &str| -> io::Result<Box<dyn Write>> {
        if cli.global_only {
            return Ok(Box::new(io::sink()));
        }
        std::fs::create_dir_all(&out_dir)?;
        Ok(Box::new(BufWriter::new(File::create(out_dir.join(name))?)))
    };
    let mut sol_f = binary("solutions.bin")?;
    let mut bln_f = binary("baselines.bin")?;
    let mut phase_f = binary("phases.bin")?;

    // ヘッダ: magic(4), version(u32), num_windows(u32), num_ant(u32)
    fn write_u32_le<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
        use byteorder::WriteBytesExt;
        w.write_u32::<LittleEndian>(v)
    }
    fn write_i64_le<W: Write>(w: &mut W, v: i64) -> io::Result<()> {
        use byteorder::WriteBytesExt;
        w.write_i64::<LittleEndian>(v)
    }
    fn write_i32_le<W: Write>(w: &mut W, v: i32) -> io::Result<()> {
        use byteorder::WriteBytesExt;
        w.write_i32::<LittleEndian>(v)
    }
    fn write_f32_le<W: Write>(w: &mut W, v: f32) -> io::Result<()> {
        use byteorder::WriteBytesExt;
        w.write_f32::<LittleEndian>(v)
    }
    fn write_f64_le<W: Write>(w: &mut W, v: f64) -> io::Result<()> {
        use byteorder::WriteBytesExt;
        w.write_f64::<LittleEndian>(v)
    }

    // solutions.bin header
    sol_f.write_all(b"gsol")?; // magic
    write_u32_le(&mut sol_f, 1)?; // version
    write_u32_le(&mut sol_f, loop_count as u32)?; // num_windows
    write_u32_le(&mut sol_f, num_ant as u32)?; // num_ant

    phase_f.write_all(b"gphi")?;
    write_u32_le(&mut phase_f, 1)?;
    write_u32_le(&mut phase_f, loop_count as u32)?;
    write_u32_le(&mut phase_f, num_ant as u32)?;

    // baselines.bin header
    bln_f.write_all(b"gbln")?;
    write_u32_le(&mut bln_f, 1)?; // version
    write_u32_le(&mut bln_f, loop_count as u32)?; // num_windows
    write_u32_le(&mut bln_f, entries.len() as u32)?; // num_baselines (一定と仮定)

    // 帯域重み用に参照帯域（最大帯域）を計算
    let bw_ref_mhz: f64 = entries
        .iter()
        .map(|e| e.header.sampling_speed as f64 / 2.0 / 1_000_000.0)
        .fold(0.0, |acc, x| acc.max(x));

    // 構造フィット用の蓄積（3局・複数窓）
    #[allow(unused_variables)]
    let mut fit_obs_closure: Vec<f64> = Vec::new();
    #[allow(unused_variables)]
    let mut fit_uv_01: Vec<(f64, f64)> = Vec::new();
    #[allow(unused_variables)]
    let mut fit_uv_12: Vec<(f64, f64)> = Vec::new();
    #[allow(unused_variables)]
    let mut fit_uv_20: Vec<(f64, f64)> = Vec::new();

    // print antenna mapping once
    if !cli.no_stdout {
        let mapping = ant_names
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!("# Antennas: {}", mapping);
    }

    // スムージング関連（--corモードのみ）
    #[derive(Clone)]
    struct WinSol {
        t_idx: i32,
        unix_sec: i64,
        len_s: f32,
        tau: Vec<f64>,
        rate: Vec<f64>,
        phase: Vec<f64>,
        diagnostics: serde_json::Value,
        utc: String,
    }
    let smooth_kind = if cli.global_only {
        SmoothKind::None
    } else {
        parse_smooth_kind(&cli.smooth)
    };
    let mut win_solutions: Vec<WinSol> = Vec::new();

    // モデル（FRNMOD相当）を読み込み
    #[derive(Deserialize)]
    struct ModelRec {
        t_idx: Option<i64>,
        tau_s: Vec<f64>,
        rate_hz: Vec<f64>,
        phase_rad: Option<Vec<f64>>,
    }
    let mut model_default = vec![Station::default(); num_ant];
    let mut model_map = BTreeMap::new();
    if let Some(mp) = &cli.model {
        let f = File::open(mp)?;
        let rdr = BufReader::new(f);
        for (lineno, lr) in rdr.lines().enumerate() {
            let line = lr?;
            if line.trim().is_empty() {
                continue;
            }
            let m: ModelRec = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(e) => {
                    anyhow::bail!("model JSON parse error at line {}: {}", lineno + 1, e);
                }
            };
            let phase = m.phase_rad.unwrap_or_else(|| vec![0.0; num_ant]);
            anyhow::ensure!(
                m.tau_s.len() >= num_ant && m.rate_hz.len() >= num_ant && phase.len() >= num_ant,
                "model line {} does not cover all antennas",
                lineno + 1
            );
            let at = |a: usize| Station {
                tau_s: m.tau_s[a],
                rate_hz: m.rate_hz[a],
                phase_rad: phase[a],
            };
            let stations = (0..num_ant)
                .map(|a| at(a).difference(at(cli.reference)))
                .collect();
            if let Some(t) = m.t_idx {
                model_map.insert(t, stations);
            } else {
                model_default = stations;
            }
        }
    }

    // 位相ソースの選択（delay or frequency）
    let phase_use_freq = cli.phase_kind.to_lowercase().starts_with("f");

    // 自動符号整合のモード
    let auto_flip_mode = cli.auto_flip.to_lowercase();

    for l1 in 0..loop_count {
        let base_start_idx = skip_sectors + l1 * length_sectors;
        let start = base_start_idx as usize;
        let end = start + length_sectors as usize;
        let epochs = &entries[0].times[start..end];
        let times: Vec<_> = epochs
            .iter()
            .map(|&t| (t - epochs[0]) as f64 * 1e-9)
            .collect();
        let prior = model_map.get(&i64::from(l1)).unwrap_or(&model_default);
        let mut data = Vec::with_capacity(entries.len());

        // 各基線の窓を同一 index で読み出し、解析
        let mut solves: Vec<BaselineSolve> = Vec::new();
        let mut win_time: Option<chrono::DateTime<chrono::Utc>> = None;
        // 収集用: 基線ごとの中間結果
        let mut baselines_json: Vec<serde_json::Value> = Vec::new();

        let mut sign_flips: Vec<(usize, usize)> = Vec::new();
        for e in &entries {
            anyhow::ensure!(
                &e.times[start..end] == epochs,
                "sector timestamps do not match in window {l1} ({})",
                e.path
            );
            let mut cursor = std::io::Cursor::new(&e.mmap[..]);
            let (mut complex_vec, t0, effective_integ_time) = read_visibility_data(
                &mut cursor,
                &e.header,
                length_sectors,
                base_start_idx,
                0,
                false,
                &[], // pp_flag_ranges
            )?;
            if win_time.is_none() {
                win_time = Some(t0);
            }

            let source = if let Some(m) = sources.get(&e.key()) {
                let (mut values, _, _) = read_visibility_data(
                    &mut io::Cursor::new(&m.mmap[..]),
                    &m.header,
                    length_sectors,
                    base_start_idx,
                    0,
                    false,
                    &[],
                )?;
                if m.a != e.a {
                    for z in &mut values {
                        *z = z.conj();
                    }
                }
                Some(values)
            } else {
                None
            };
            let reverse = auto_flip_mode == "header" && ant_names[&e.a] != e.header.station1_name;
            if reverse {
                sign_flips.push((e.a, e.b));
            }
            prepare_visibilities(
                &mut complex_vec,
                e,
                &times,
                Corrections {
                    bp: bp_map
                        .get(&e.key())
                        .or(bp_data_all.as_ref())
                        .map(Vec::as_slice),
                    source: source.as_deref(),
                    prior: prior[e.a].difference(prior[e.b]),
                    reverse,
                    rfi: &cli.rfi,
                },
            )?;
            let channels = e.header.fft_point as usize / 2;
            let df = e.header.sampling_speed as f64 / e.header.fft_point as f64;
            data.push(fringe::Baseline::new(
                e.a,
                e.b,
                channels,
                df,
                &complex_vec,
                source.as_deref(),
                antenna_weights[e.a] * antenna_weights[e.b],
            ));

            // Independent baseline peaks are diagnostics, not the observations
            // passed to the global least-squares solver.
            let (freq_rate_array, padding_length) = process_fft(
                &complex_vec,
                length_sectors,
                e.header.fft_point,
                e.header.sampling_speed,
                &[],
                cli.rate_padding,
            );
            let delay_rate_2d_data_comp =
                process_ifft(&freq_rate_array, e.header.fft_point, padding_length);

            let analysis = analyze_results(
                &freq_rate_array,
                &delay_rate_2d_data_comp,
                &e.header,
                length_sectors,
                effective_integ_time,
                &t0,
                padding_length,
                &args,
                args.primary_search_mode(),
            );

            let tau_s = analysis.residual_delay as f64 / e.header.sampling_speed as f64;
            let rate_hz = analysis.residual_rate as f64;
            let snr = analysis.delay_snr as f64;
            let phase_rad = mean_phase(
                &complex_vec,
                channels,
                df,
                &times,
                Station {
                    tau_s,
                    rate_hz,
                    phase_rad: 0.0,
                },
            );
            let w_tau: f64;
            let w_rate: f64;
            if cli.crlb_weight {
                let bw_hz = e.header.sampling_speed as f64 / 2.0; // 半帯域
                let t_obs = (length_sectors as f64) * (effective_integ_time as f64);
                let two_pi = std::f64::consts::PI * 2.0;
                let sigma_tau = (1.0 / (two_pi * (snr as f64) * bw_hz)).max(1e-12);
                let sigma_rate = (1.0 / (two_pi * (snr as f64) * t_obs)).max(1e-12);
                w_tau = 1.0 / (sigma_tau * sigma_tau);
                w_rate = 1.0 / (sigma_rate * sigma_rate);
            } else {
                let mut w = (snr * snr).max(1e-20);
                if cli.bw_weight {
                    let bw_mhz = e.header.sampling_speed as f64 / 2.0 / 1_000_000.0;
                    let scale = (bw_mhz / bw_ref_mhz).powi(2);
                    w *= scale.max(1e-12);
                }
                w_tau = w;
                w_rate = w;
            }

            let w_phase = (snr * snr).max(1e-20);
            solves.push(BaselineSolve {
                a: e.a,
                b: e.b,
                tau_s,
                rate_hz,
                w_tau,
                w_rate,
                phase_rad,
                w_phase,
            });

            // 常に基線レコードは収集（バイナリ出力のため）。JSONへの埋め込みは後段のフラグで制御
            baselines_json.push(serde_json::json!({
                "a": e.a,
                "b": e.b,
                "tau_s": tau_s,
                "rate_hz": rate_hz,
                "rate_s_per_s": rate_to_ss(rate_hz, obs_freq_hz),
                "snr": snr,
                "phase_rad": phase_rad,
                "weight_tau": w_tau,
                "weight_rate": w_rate,
                "phase_deg_peak": if phase_use_freq { analysis.freq_phase as f64 } else { analysis.delay_phase as f64 },
            }));
        }

        // Optional robust baseline diagnostics can downweight suspect
        // baselines. Never substitute the peak-based estimates for the S3 fit.
        if let Some(kind) = &cli.robust {
            let mut sol = solve_antenna_tau_rate(num_ant, cli.reference, &solves);
            let weights: Vec<_> = solves.iter().map(|s| s.w_phase).collect();
            let kind_l = kind.to_lowercase();
            let default_c = if kind_l == "huber" { 1.345 } else { 4.685 };
            let c = cli.robust_c.unwrap_or(default_c);
            for _ in 0..cli.robust_iters {
                // 残差（基線）を計算
                let mut r_tau: Vec<f64> = Vec::with_capacity(solves.len());
                let mut r_rate: Vec<f64> = Vec::with_capacity(solves.len());
                for s in &solves {
                    let dt = sol.tau_s[s.a] - sol.tau_s[s.b];
                    let dr = sol.rate_hz[s.a] - sol.rate_hz[s.b];
                    r_tau.push(s.tau_s - dt);
                    r_rate.push(s.rate_hz - dr);
                }
                // スケール推定（MAD）
                fn mad_scale(v: &mut [f64]) -> f64 {
                    if v.is_empty() {
                        return 1.0;
                    }
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let med = v[v.len() / 2];
                    let mut devs: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
                    devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let mad = devs[devs.len() / 2];
                    let s = mad * 1.4826; // 正規分布に対する補正
                    if s.is_finite() && s > 1e-20 {
                        s
                    } else {
                        1.0
                    }
                }
                let mut r_tau_copy = r_tau.clone();
                let mut r_rate_copy = r_rate.clone();
                let s_tau = mad_scale(&mut r_tau_copy);
                let s_rate = mad_scale(&mut r_rate_copy);

                // 重み更新
                let mut new_solves: Vec<BaselineSolve> = Vec::with_capacity(solves.len());
                for (i, s) in solves.iter().enumerate() {
                    let u_tau = (r_tau[i] / s_tau).abs();
                    let u_rate = (r_rate[i] / s_rate).abs();
                    let w_rt = if kind_l == "huber" {
                        let wt = if u_tau <= c { 1.0 } else { c / u_tau };
                        let wr = if u_rate <= c { 1.0 } else { c / u_rate };
                        (wt, wr)
                    } else {
                        // tukey
                        let wt = if u_tau < c {
                            let t = 1.0 - (u_tau / c) * (u_tau / c);
                            t * t
                        } else {
                            0.0
                        };
                        let wr = if u_rate < c {
                            let t = 1.0 - (u_rate / c) * (u_rate / c);
                            t * t
                        } else {
                            0.0
                        };
                        (wt, wr)
                    };
                    let w_tau = (s.w_tau * w_rt.0.max(1e-6)).max(1e-12);
                    let w_rate = (s.w_rate * w_rt.1.max(1e-6)).max(1e-12);
                    // phase weightも同様に縮退を避けるための下限を設けつつスケール
                    let w_phase = (s.w_phase * ((w_rt.0 + w_rt.1) * 0.5).max(1e-6)).max(1e-12);
                    new_solves.push(BaselineSolve {
                        a: s.a,
                        b: s.b,
                        tau_s: s.tau_s,
                        rate_hz: s.rate_hz,
                        w_tau,
                        w_rate,
                        phase_rad: s.phase_rad,
                        w_phase,
                    });
                }
                sol = solve_antenna_tau_rate(num_ant, cli.reference, &new_solves);
                // 以降の表示・位相解には更新後の重みを使う
                solves = new_solves;
            }
            for ((bl, s), w) in data.iter_mut().zip(&solves).zip(weights) {
                bl.reweight(s.w_phase / w);
            }
        }
        let fit = fringe::fit(
            &data,
            &fringe::Options {
                antennas: num_ant,
                reference: cli.reference,
                times: &times,
                interval: f64::from(ts),
                padding: cli.rate_padding,
                search: search_enabled,
                delay_window: &cli.delay_window,
                rate_window: &cli.rate_window,
                max_iter: cli.max_iter,
            },
        )?;
        if !fit.converged {
            eprintln!(
                "#WARN: window {l1}: S3 fit did not converge in {} steps",
                fit.iterations
            );
        }
        let sol_res = global_ls::AntennaSolution {
            tau_s: fit.stations.iter().map(|s| s.tau_s).collect(),
            rate_hz: fit.stations.iter().map(|s| s.rate_hz).collect(),
        };
        let mut sol = sol_res.clone();
        let mut phi_ant = Vec::with_capacity(num_ant);
        for (a, s) in fit.stations.iter().enumerate() {
            sol.tau_s[a] += prior[a].tau_s;
            sol.rate_hz[a] += prior[a].rate_hz;
            let phase = s.phase_rad + prior[a].phase_rad;
            phi_ant.push(phase.sin().atan2(phase.cos()));
        }
        let diagnostics = serde_json::json!({
            "method": "Schwab-Cotton S3",
            "last_step_rad": fit.last_step_rad,
            "parameters": 3 * (ants_set.len() - 1),
            "dof": fit.samples - 3 * (ants_set.len() - 1),
            "samples": fit.samples, "paths": fit.paths, "iterations": fit.iterations,
            "converged": fit.converged, "initial_mean_s3": fit.initial_loss, "mean_s3": fit.loss,
        });

        let utc = win_time.unwrap_or_else(chrono::Utc::now).to_rfc3339();
        // バイナリ: solutions.bin へ書き込み（RAW）
        let unix_sec = win_time.unwrap_or_else(chrono::Utc::now).timestamp();
        write_i32_le(&mut sol_f, l1)?;
        write_i64_le(&mut sol_f, unix_sec)?;
        write_f32_le(&mut sol_f, (length_sectors as f32) * ts)?;
        for v in &sol.tau_s {
            write_f64_le(&mut sol_f, *v)?;
        }
        for v in &sol.rate_hz {
            write_f64_le(&mut sol_f, *v)?;
        }

        write_i32_le(&mut phase_f, l1)?;
        write_i64_le(&mut phase_f, unix_sec)?;
        write_f32_le(&mut phase_f, length_sectors as f32 * ts)?;
        for &phase in &phi_ant {
            write_f64_le(&mut phase_f, phase)?;
        }
        // バイナリ: baselines.bin へ書き込み（a,b,tau,rate,snr,w_tau,w_rate）
        for bj in &baselines_json {
            let a = bj["a"].as_u64().unwrap_or(0) as u16;
            let b = bj["b"].as_u64().unwrap_or(0) as u16;
            let tau = bj["tau_s"].as_f64().unwrap_or(0.0);
            let rate = bj["rate_hz"].as_f64().unwrap_or(0.0);
            let snr = bj["snr"].as_f64().unwrap_or(0.0) as f32;
            let wt = bj.get("weight_tau").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let wr = bj
                .get("weight_rate")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0);
            use byteorder::WriteBytesExt;
            bln_f.write_u16::<LittleEndian>(a)?;
            bln_f.write_u16::<LittleEndian>(b)?;
            write_f64_le(&mut bln_f, tau)?;
            write_f64_le(&mut bln_f, rate)?;
            write_f32_le(&mut bln_f, snr)?;
            write_f64_le(&mut bln_f, wt)?;
            write_f64_le(&mut bln_f, wr)?;
        }

        // テキスト/JSON 出力: スムージング指定時は即時出力せずに蓄積
        if smooth_kind != SmoothKind::None {
            win_solutions.push(WinSol {
                t_idx: l1,
                unix_sec,
                len_s: (length_sectors as f32) * ts,
                phase: phi_ant,
                diagnostics,
                tau: sol.tau_s.clone(),
                rate: sol.rate_hz.clone(),
                utc: utc.clone(),
            });
            continue;
        }
        if cli.no_stdout && cli.output.is_none() {
            continue;
        }
        if cli.pretty || cli.global_only {
            writeln!(
                out,
                "Global FFT + S3: samples={} steps={} converged={} mean S3={:.8e} -> {:.8e}",
                fit.samples, fit.iterations, fit.converged, fit.initial_loss, fit.loss
            )?;
            if cli.global_only || cli.dump_baseline {
                writeln!(
                    out,
                    "Baseline peaks: a-b   tau [s]    rate [Hz]    phase [deg]    SNR"
                )?;
                for (bl, bj) in solves.iter().zip(&baselines_json) {
                    writeln!(
                        out,
                        "{}-{}  {:.8e} {:.8e} {:.3} {:.2}",
                        bl.a,
                        bl.b,
                        bl.tau_s,
                        bl.rate_hz,
                        bl.phase_rad.to_degrees(),
                        bj["snr"].as_f64().unwrap_or_default()
                    )?;
                }
            }
            // Build diagnostics
            // Connectivity from solves (final weights)
            let mut adj: std::collections::HashMap<usize, Vec<usize>> =
                std::collections::HashMap::new();
            for s in &solves {
                adj.entry(s.a).or_default().push(s.b);
                adj.entry(s.b).or_default().push(s.a);
            }
            let mut visited: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut st = vec![cli.reference];
            while let Some(u) = st.pop() {
                if visited.insert(u) {
                    if let Some(nei) = adj.get(&u) {
                        for &v in nei {
                            if !visited.contains(&v) {
                                st.push(v);
                            }
                        }
                    }
                }
            }
            let baselines_used: Vec<&BaselineSolve> = solves
                .iter()
                .filter(|s| visited.contains(&s.a) && visited.contains(&s.b))
                .collect();
            let used = baselines_used.len();
            let ignored = solves.len().saturating_sub(used);
            // Build B and cond estimate
            let mut ants_in_comp: Vec<usize> = visited.iter().cloned().collect();
            ants_in_comp.sort_unstable();
            let mut col_map: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();
            let mut idx = 0usize;
            for &a in &ants_in_comp {
                if a == cli.reference {
                    continue;
                }
                col_map.insert(a, idx);
                idx += 1;
            }
            let n_unknowns = col_map.len();
            let m_rows = used;
            let mut b = DMatrix::<f64>::zeros(m_rows, n_unknowns.max(1));
            for (i, s) in baselines_used.iter().enumerate() {
                if let Some(&jp) = col_map.get(&s.a) {
                    b[(i, jp)] += 1.0;
                }
                if let Some(&jq) = col_map.get(&s.b) {
                    b[(i, jq)] -= 1.0;
                }
            }
            let mut bw = DMatrix::<f64>::zeros(m_rows, n_unknowns.max(1));
            for i in 0..m_rows {
                let wi = baselines_used[i].w_tau.max(1e-20).sqrt();
                for j in 0..n_unknowns {
                    bw[(i, j)] = wi * b[(i, j)];
                }
            }
            let svd = SVD::new(bw.clone(), true, false);
            let sv = svd.singular_values;
            let mut cond_txt = String::from("n/a");
            if !sv.is_empty() && n_unknowns >= 1 {
                let mut smax = 0.0f64;
                let mut smin = f64::INFINITY;
                for v in sv.iter().cloned() {
                    if v > smax {
                        smax = v;
                    }
                    if v > 1e-14 && v < smin {
                        smin = v;
                    }
                }
                if smin.is_finite() && smax.is_finite() && smin > 0.0 {
                    let c = smax / smin;
                    cond_txt = format!("{:.3e}", c);
                }
            }
            let dof = (m_rows as isize) - (n_unknowns as isize);

            // Residuals and RMSE
            let mut r_tau_s: Vec<f64> = Vec::with_capacity(used);
            let mut r_rate_ss: Vec<f64> = Vec::with_capacity(used);
            for s in &baselines_used {
                // 残差RMSEは残差解で評価（--model適用時も同一基準で比較）
                let dt = sol_res.tau_s[s.a] - sol_res.tau_s[s.b];
                let dr = sol_res.rate_hz[s.a] - sol_res.rate_hz[s.b];
                r_tau_s.push(s.tau_s - dt);
                r_rate_ss.push(rate_to_ss(s.rate_hz - dr, obs_freq_hz));
            }
            let rmse = |v: &Vec<f64>| -> f64 {
                if v.is_empty() {
                    0.0
                } else {
                    let ss: f64 = v.iter().map(|x| x * x).sum();
                    (ss / (v.len() as f64)).sqrt()
                }
            };
            let rmse_tau_s = rmse(&r_tau_s);
            let rmse_rate_ss = rmse(&r_rate_ss);

            // Print pretty block
            writeln!(
                out,
                "t_idx={} utc={} len_s={:.3}",
                l1,
                utc,
                (length_sectors as f32) * ts
            )?;
            if obs_freq_hz > 0.0 {
                writeln!(out, "observing_frequency={:.6} Hz (rate=s/s)", obs_freq_hz)?;
            }
            // Antenna mapping
            let mut names_line = String::new();
            let mut keys: Vec<usize> = ant_names.keys().cloned().collect();
            keys.sort_unstable();
            for k in keys {
                let name = ant_names.get(&k).unwrap();
                names_line.push_str(&format!(
                    " {}={}{}",
                    k,
                    name,
                    if k == cli.reference { "(ref)" } else { "" }
                ));
            }
            writeln!(out, "Antennas:{}", names_line)?;
            // Connected/condition diagnostics
            // (already printed above; avoid duplicate)
            writeln!(
                out,
                "Baseline peak RMSE: tau={:.3e} s, rate={:.3e} s/s",
                rmse_tau_s, rmse_rate_ss
            )?;
            if !sign_flips.is_empty() {
                let flips_str = sign_flips
                    .iter()
                    .map(|(a, b)| format!("{}:{}", a, b))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(out, "Sign flips: {}", flips_str)?;
            }
            // Connected/condition diagnostics
            writeln!(
                out,
                "Connected: ants={} used_baselines={} ignored={} dof={} cond={}",
                ants_in_comp.len(),
                used,
                ignored,
                dof,
                cond_txt
            )?;

            // Closure phase stats over available triangles
            let mut phase_map: std::collections::HashMap<(usize, usize), f64> =
                std::collections::HashMap::new();
            for s in &solves {
                if s.w_phase > 0.0 && visited.contains(&s.a) && visited.contains(&s.b) {
                    phase_map.insert((s.a, s.b), s.phase_rad);
                }
            }
            let wrap = |x: f64| -> f64 {
                let mut y = (x + std::f64::consts::PI) % (2.0 * std::f64::consts::PI);
                if y < 0.0 {
                    y += 2.0 * std::f64::consts::PI;
                }
                y - std::f64::consts::PI
            };
            let mut tri_count = 0usize;
            let mut abs_sum = 0.0f64;
            let mut abs_max = 0.0f64;
            let mut tri_cp_012: Option<f64> = None;
            for i1 in 0..ants_in_comp.len() {
                for i2 in (i1 + 1)..ants_in_comp.len() {
                    for i3 in (i2 + 1)..ants_in_comp.len() {
                        let a = ants_in_comp[i1];
                        let b = ants_in_comp[i2];
                        let c = ants_in_comp[i3];
                        let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(b, a)) {
                            -p
                        } else {
                            continue;
                        };
                        let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(c, b)) {
                            -p
                        } else {
                            continue;
                        };
                        let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(a, c)) {
                            -p
                        } else {
                            continue;
                        };
                        let cp_all = wrap(phi_ab + phi_bc + phi_ca);
                        let cp = cp_all.abs();
                        let cp_deg = cp.to_degrees();
                        tri_count += 1;
                        abs_sum += cp_deg;
                        if cp_deg > abs_max {
                            abs_max = cp_deg;
                        }
                        if num_ant == 3 && a == 0 && b == 1 && c == 2 {
                            tri_cp_012 = Some(cp_all);
                        }
                    }
                }
            }
            if tri_count > 0 {
                writeln!(
                    out,
                    "Closure phase: triangles={} mean_abs={:.3} deg max_abs={:.3} deg",
                    tri_count,
                    abs_sum / (tri_count as f64),
                    abs_max
                )?;
                if cli.closure_top > 0 {
                    // collect all closure values with triangles
                    let mut items: Vec<(usize, usize, usize, f64)> = Vec::new();
                    for i1 in 0..ants_in_comp.len() {
                        for i2 in (i1 + 1)..ants_in_comp.len() {
                            for i3 in (i2 + 1)..ants_in_comp.len() {
                                let a = ants_in_comp[i1];
                                let b = ants_in_comp[i2];
                                let c = ants_in_comp[i3];
                                let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(b, a)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(c, b)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(a, c)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let cp = wrap(phi_ab + phi_bc + phi_ca).abs().to_degrees();
                                items.push((a, b, c, cp));
                            }
                        }
                    }
                    items.sort_by(|x, y| y.3.partial_cmp(&x.3).unwrap());
                    let topn = items.into_iter().take(cli.closure_top);
                    writeln!(out, "Worst closure triangles (deg):")?;
                    for (a, b, c, cp) in topn {
                        writeln!(out, "  ({},{},{}) -> {:.3}", a, b, c, cp)?;
                    }
                }
            }
            // Auto fixed-redundant check for pretty output (by station names)
            {
                // build name-of-id map
                let mut id2name: std::collections::HashMap<usize, String> =
                    std::collections::HashMap::new();
                for (id, name) in &ant_names {
                    id2name.insert(*id, name.clone());
                }
                // helper normalize
                let norm = |a: &str, b: &str| -> (String, String) {
                    if a <= b {
                        (a.to_string(), b.to_string())
                    } else {
                        (b.to_string(), a.to_string())
                    }
                };
                // auto groups
                let mut groups: Vec<((String, String), (String, String))> = Vec::new();
                let present: std::collections::HashSet<String> =
                    id2name.values().cloned().collect();
                let has = |s: &str| -> bool { present.contains(s) };
                if cli.redundant_fixed.is_empty() {
                    if has("YAMAGU32") && has("YAMAGU34") && has("HITACH32") {
                        groups.push((norm("YAMAGU32", "HITACH32"), norm("YAMAGU34", "HITACH32")));
                        writeln!(
                            out,
                            "Auto redundant fixed: YAMAGU32-HITACH32 : YAMAGU34-HITACH32"
                        )?;
                    }
                    if has("YAMAGU32") && has("YAMAGU34") && has("TAKAHA32") {
                        groups.push((norm("YAMAGU32", "TAKAHA32"), norm("YAMAGU34", "TAKAHA32")));
                        writeln!(
                            out,
                            "Auto redundant fixed: YAMAGU32-TAKAHA32 : YAMAGU34-TAKAHA32"
                        )?;
                    }
                } else {
                    for g in &cli.redundant_fixed {
                        if let Some((p1, p2)) = g.split_once(':') {
                            if let Some((a, b)) = p1.split_once('-') {
                                if let Some((c, d)) = p2.split_once('-') {
                                    groups
                                        .push((norm(a.trim(), b.trim()), norm(c.trim(), d.trim())));
                                }
                            }
                        }
                    }
                }
                if !groups.is_empty() {
                    // iterate triangles and report matches
                    for i1 in 0..ants_in_comp.len() {
                        for i2 in (i1 + 1)..ants_in_comp.len() {
                            for i3 in (i2 + 1)..ants_in_comp.len() {
                                let a = ants_in_comp[i1];
                                let b = ants_in_comp[i2];
                                let c = ants_in_comp[i3];
                                let (an, bn, cn) = (
                                    ant_names.get(&a).unwrap(),
                                    ant_names.get(&b).unwrap(),
                                    ant_names.get(&c).unwrap(),
                                );
                                let tri_pairs = [norm(an, bn), norm(bn, cn), norm(cn, an)];
                                let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(b, a)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(c, b)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                                    p
                                } else if let Some(&p) = phase_map.get(&(a, c)) {
                                    -p
                                } else {
                                    continue;
                                };
                                let cpv = wrap(phi_ab + phi_bc + phi_ca);
                                for (p1, p2) in &groups {
                                    let mut matched = 0;
                                    for tp in &tri_pairs {
                                        if tp == p1 || tp == p2 {
                                            matched += 1;
                                        }
                                    }
                                    if matched == 2 {
                                        let nr = if tri_pairs[0] != *p1 && tri_pairs[0] != *p2 {
                                            &tri_pairs[0]
                                        } else if tri_pairs[1] != *p1 && tri_pairs[1] != *p2 {
                                            &tri_pairs[1]
                                        } else {
                                            &tri_pairs[2]
                                        };
                                        // find ids for names
                                        let ida = id2name
                                            .iter()
                                            .find(|(_, s)| s.as_str() == nr.0.as_str())
                                            .map(|(k, _v)| *k);
                                        let idb = id2name
                                            .iter()
                                            .find(|(_, s)| s.as_str() == nr.1.as_str())
                                            .map(|(k, _v)| *k);
                                        if let (Some(ia), Some(ib)) = (ida, idb) {
                                            let phi_nr = if let Some(&p) = phase_map.get(&(ia, ib))
                                            {
                                                p
                                            } else if let Some(&p) = phase_map.get(&(ib, ia)) {
                                                -p
                                            } else {
                                                continue;
                                            };
                                            let mut d = ((cpv - phi_nr) + std::f64::consts::PI)
                                                % (2.0 * std::f64::consts::PI);
                                            if d < 0.0 {
                                                d += 2.0 * std::f64::consts::PI;
                                            }
                                            d -= std::f64::consts::PI;
                                            let diff = d.to_degrees().abs();
                                            writeln!(out, "Fixed-redundant match in tri ({},{},{}): cp={:.3} deg, phi({}-{})={:.3} deg, |diff|={:.3} deg", an,bn,cn, cpv.to_degrees(), nr.0, nr.1, phi_nr.to_degrees(), diff)?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Accumulate time-series closure and uv for 3 antennas (for time-series fitting)
            if num_ant == 3 {
                if let (Some(cp_obs), Some(t0)) = (tri_cp_012, win_time) {
                    if let (Some((u01, v01)), Some((u12, v12)), Some((u20, v20))) = (
                        compute_uv_for_pair(&entries, &ant_names, 0, 1, t0),
                        compute_uv_for_pair(&entries, &ant_names, 1, 2, t0),
                        compute_uv_for_pair(&entries, &ant_names, 2, 0, t0),
                    ) {
                        fit_obs_closure.push(cp_obs);
                        fit_uv_01.push((u01, v01));
                        fit_uv_12.push((u12, v12));
                        fit_uv_20.push((u20, v20));
                    }
                }
            }
            // NOTE: Single-window ad-hoc double fit removed; use time-series fit in upcoming --fit-model.
            writeln!(
                out,
                "idx  name                tau [s]         rate [Hz]       rate [s/s]       phase [deg]"
            )?;
            writeln!(
                out,
                "---- ------------------- --------------- --------------- --------------- ---------------"
            )?;
            for (ant, &phase) in phi_ant.iter().enumerate().take(num_ant) {
                let name = ant_names
                    .get(&ant)
                    .cloned()
                    .unwrap_or_else(|| "?".to_string());
                let mark = if ant == cli.reference { " (ref)" } else { "" };
                writeln!(
                    out,
                    "{:<4}{:<19}{:>15.6e} {:>15.6e} {:>15.6e} {:>15.3}",
                    ant,
                    format!("{}{}", name, mark),
                    sol.tau_s[ant],
                    sol.rate_hz[ant],
                    rate_to_ss(sol.rate_hz[ant], obs_freq_hz),
                    phase.to_degrees()
                )?;
            }
        } else if cli.plain {
            let tau_str = sol
                .tau_s
                .iter()
                .map(|v| format!("{:.9e}", v))
                .collect::<Vec<_>>()
                .join(",");
            let rate_str = sol
                .rate_hz
                .iter()
                .map(|v| format!("{:.9e}", rate_to_ss(*v, obs_freq_hz)))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                out,
                "t_idx={} utc={} len_s={:.3} tau_s=[{}] rate_ss=[{}] phase_rad={:?}",
                l1,
                utc,
                (length_sectors as f32) * ts,
                tau_str,
                rate_str,
                phi_ant
            )?;
        } else {
            // Recompute diagnostics for JSON
            let mut adj: std::collections::HashMap<usize, Vec<usize>> =
                std::collections::HashMap::new();
            for s in &solves {
                adj.entry(s.a).or_default().push(s.b);
                adj.entry(s.b).or_default().push(s.a);
            }
            let mut visited: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut st = vec![cli.reference];
            while let Some(u) = st.pop() {
                if visited.insert(u) {
                    if let Some(nei) = adj.get(&u) {
                        for &v in nei {
                            if !visited.contains(&v) {
                                st.push(v);
                            }
                        }
                    }
                }
            }
            let baselines_used: Vec<&BaselineSolve> = solves
                .iter()
                .filter(|s| visited.contains(&s.a) && visited.contains(&s.b))
                .collect();
            let used = baselines_used.len();
            let ignored = solves.len().saturating_sub(used);
            let mut ants_in_comp: Vec<usize> = visited.iter().cloned().collect();
            ants_in_comp.sort_unstable();
            let mut col_map: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();
            let mut idx = 0usize;
            for &a in &ants_in_comp {
                if a == cli.reference {
                    continue;
                }
                col_map.insert(a, idx);
                idx += 1;
            }
            let n_unknowns = col_map.len();
            let m_rows = used;
            let mut b = DMatrix::<f64>::zeros(m_rows, n_unknowns.max(1));
            for (i, s) in baselines_used.iter().enumerate() {
                if let Some(&jp) = col_map.get(&s.a) {
                    b[(i, jp)] += 1.0;
                }
                if let Some(&jq) = col_map.get(&s.b) {
                    b[(i, jq)] -= 1.0;
                }
            }
            let mut bw = DMatrix::<f64>::zeros(m_rows, n_unknowns.max(1));
            for i in 0..m_rows {
                let wi = baselines_used[i].w_tau.max(1e-20).sqrt();
                for j in 0..n_unknowns {
                    bw[(i, j)] = wi * b[(i, j)];
                }
            }
            let svd = SVD::new(bw.clone(), true, false);
            let sv = svd.singular_values;
            let mut cond_val: Option<f64> = None;
            if !sv.is_empty() && n_unknowns >= 1 {
                let mut smax = 0.0;
                let mut smin = f64::INFINITY;
                for v in sv.iter().cloned() {
                    if v > smax {
                        smax = v;
                    }
                    if v > 1e-14 && v < smin {
                        smin = v;
                    }
                }
                if smin.is_finite() && smax.is_finite() && smin > 0.0 {
                    cond_val = Some(smax / smin);
                }
            }
            let dof = (m_rows as isize) - (n_unknowns as isize);
            // Closure stats
            let mut phase_map: std::collections::HashMap<(usize, usize), f64> =
                std::collections::HashMap::new();
            for s in &solves {
                if s.w_phase > 0.0 && visited.contains(&s.a) && visited.contains(&s.b) {
                    phase_map.insert((s.a, s.b), s.phase_rad);
                }
            }
            let wrap = |x: f64| -> f64 {
                let mut y = (x + std::f64::consts::PI) % (2.0 * std::f64::consts::PI);
                if y < 0.0 {
                    y += 2.0 * std::f64::consts::PI;
                }
                y - std::f64::consts::PI
            };
            let mut tri_count = 0usize;
            let mut abs_sum = 0.0f64;
            let mut abs_max = 0.0f64;
            for i1 in 0..ants_in_comp.len() {
                for i2 in (i1 + 1)..ants_in_comp.len() {
                    for i3 in (i2 + 1)..ants_in_comp.len() {
                        let a = ants_in_comp[i1];
                        let b = ants_in_comp[i2];
                        let c = ants_in_comp[i3];
                        let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(b, a)) {
                            -p
                        } else {
                            continue;
                        };
                        let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(c, b)) {
                            -p
                        } else {
                            continue;
                        };
                        let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                            p
                        } else if let Some(&p) = phase_map.get(&(a, c)) {
                            -p
                        } else {
                            continue;
                        };
                        let cpv = wrap(phi_ab + phi_bc + phi_ca);
                        let cp = cpv.abs().to_degrees();
                        tri_count += 1;
                        abs_sum += cp;
                        if cp > abs_max {
                            abs_max = cp;
                        }
                    }
                }
            }

            // Optionally collect worst closure triangles
            let worst_json = if cli.closure_top > 0 {
                let mut items: Vec<(usize, usize, usize, f64)> = Vec::new();
                for i1 in 0..ants_in_comp.len() {
                    for i2 in (i1 + 1)..ants_in_comp.len() {
                        for i3 in (i2 + 1)..ants_in_comp.len() {
                            let a = ants_in_comp[i1];
                            let b = ants_in_comp[i2];
                            let c = ants_in_comp[i3];
                            let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(b, a)) {
                                -p
                            } else {
                                continue;
                            };
                            let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(c, b)) {
                                -p
                            } else {
                                continue;
                            };
                            let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(a, c)) {
                                -p
                            } else {
                                continue;
                            };
                            let cp = wrap(phi_ab + phi_bc + phi_ca).abs().to_degrees();
                            items.push((a, b, c, cp));
                        }
                    }
                }
                items.sort_by(|x, y| y.3.partial_cmp(&x.3).unwrap());
                let arr: Vec<serde_json::Value> = items
                    .into_iter()
                    .take(cli.closure_top)
                    .map(|(a, b, c, cp)| serde_json::json!({"tri":[a,b,c],"abs_deg":cp}))
                    .collect();
                Some(arr)
            } else {
                None
            };

            let rate_ss: Vec<f64> = sol
                .rate_hz
                .iter()
                .map(|v| rate_to_ss(*v, obs_freq_hz))
                .collect();

            let antennas_json: Vec<serde_json::Value> = sol
                .tau_s
                .iter()
                .enumerate()
                .map(|(idx, &tau)| {
                    let name = ant_names
                        .get(&{ idx })
                        .cloned()
                        .unwrap_or_else(|| "?".to_string());
                    serde_json::json!({
                        "id": idx,
                        "name": name,
                        "tau_s": tau,
                        "phase_rad": phi_ant[idx],
                        "rate_hz": sol.rate_hz[idx],
                        "rate_s_per_s": rate_ss[idx],
                    })
                })
                .collect();

            let mut obj = serde_json::json!({
                "t_idx": l1,
                "utc": utc,
                "tau_s": sol.tau_s,
                "phase_rad": phi_ant,
                "global_fit": diagnostics,
                "rate_s_per_s": rate_ss,
                "rate_hz": sol.rate_hz,
                "observing_frequency_hz": obs_freq_hz,
                "win_len_s": (length_sectors as f32) * ts,
                "reference": cli.reference,
                "antennas": antennas_json,
                "diagnostics": {
                    "used_baselines": used,
                    "ignored_baselines": ignored,
                    "dof": dof,
                    "cond": cond_val,
                    "closure": {"triangles": tri_count, "mean_abs_deg": if tri_count>0 { abs_sum/(tri_count as f64) } else { 0.0 }, "max_abs_deg": abs_max},
                    "sign_flips": sign_flips.iter().map(|(a,b)| vec![*a as i64, *b as i64]).collect::<Vec<_>>()
                }
            });
            // Fixed redundant groups (by station names), check cp ~= phi(nonredundant) for matching triangles
            {
                // helper: normalize name pair (order-insensitive)
                fn norm_pair(a: &str, b: &str) -> (String, String) {
                    if a <= b {
                        (a.to_string(), b.to_string())
                    } else {
                        (b.to_string(), a.to_string())
                    }
                }
                // build name-of-id map
                let mut id2name: std::collections::HashMap<usize, String> =
                    std::collections::HashMap::new();
                for (id, name) in &ant_names {
                    id2name.insert(*id, name.clone());
                }
                // parse fixed groups
                let mut groups: Vec<((String, String), (String, String))> = Vec::new();
                if !cli.redundant_fixed.is_empty() {
                    for g in &cli.redundant_fixed {
                        if let Some((p1, p2)) = g.split_once(':') {
                            if let Some((a, b)) = p1.split_once('-') {
                                if let Some((c, d)) = p2.split_once('-') {
                                    groups.push((
                                        norm_pair(a.trim(), b.trim()),
                                        norm_pair(c.trim(), d.trim()),
                                    ));
                                }
                            }
                        }
                    }
                } else {
                    // auto-generate for common 4-antenna setup
                    let present: std::collections::HashSet<String> =
                        id2name.values().cloned().collect();
                    let has = |s: &str| -> bool { present.contains(s) };
                    if has("YAMAGU32") && has("YAMAGU34") && has("HITACH32") {
                        groups.push((
                            norm_pair("YAMAGU32", "HITACH32"),
                            norm_pair("YAMAGU34", "HITACH32"),
                        ));
                        if cli.pretty {
                            writeln!(
                                out,
                                "Auto redundant fixed: YAMAGU32-HITACH32 : YAMAGU34-HITACH32"
                            )?;
                        }
                    }
                    if has("YAMAGU32") && has("YAMAGU34") && has("TAKAHA32") {
                        groups.push((
                            norm_pair("YAMAGU32", "TAKAHA32"),
                            norm_pair("YAMAGU34", "TAKAHA32"),
                        ));
                        if cli.pretty {
                            writeln!(
                                out,
                                "Auto redundant fixed: YAMAGU32-TAKAHA32 : YAMAGU34-TAKAHA32"
                            )?;
                        }
                    }
                }
                // iterate triangles
                let mut report_fixed: Vec<serde_json::Value> = Vec::new();
                for i1 in 0..ants_in_comp.len() {
                    for i2 in (i1 + 1)..ants_in_comp.len() {
                        for i3 in (i2 + 1)..ants_in_comp.len() {
                            let a = ants_in_comp[i1];
                            let b = ants_in_comp[i2];
                            let c = ants_in_comp[i3];
                            let an = id2name.get(&a);
                            let bn = id2name.get(&b);
                            let cn = id2name.get(&c);
                            if an.is_none() || bn.is_none() || cn.is_none() {
                                continue;
                            }
                            let (an, bn, cn) = (an.unwrap(), bn.unwrap(), cn.unwrap());
                            let tri_pairs =
                                [norm_pair(an, bn), norm_pair(bn, cn), norm_pair(cn, an)];
                            // compute cp (radians)
                            let phi_ab = if let Some(&p) = phase_map.get(&(a, b)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(b, a)) {
                                -p
                            } else {
                                continue;
                            };
                            let phi_bc = if let Some(&p) = phase_map.get(&(b, c)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(c, b)) {
                                -p
                            } else {
                                continue;
                            };
                            let phi_ca = if let Some(&p) = phase_map.get(&(c, a)) {
                                p
                            } else if let Some(&p) = phase_map.get(&(a, c)) {
                                -p
                            } else {
                                continue;
                            };
                            let cpv = wrap(phi_ab + phi_bc + phi_ca);
                            // check each fixed group
                            for (p1, p2) in &groups {
                                let mut matched = 0;
                                for tp in &tri_pairs {
                                    if tp == p1 || tp == p2 {
                                        matched += 1;
                                    }
                                }
                                if matched == 2 {
                                    // find nonredundant pair in this triangle
                                    let nr = if tri_pairs[0] != *p1 && tri_pairs[0] != *p2 {
                                        &tri_pairs[0]
                                    } else if tri_pairs[1] != *p1 && tri_pairs[1] != *p2 {
                                        &tri_pairs[1]
                                    } else {
                                        &tri_pairs[2]
                                    };
                                    // map nr name-pair back to ids (order as given in name pair)
                                    let (na, nb) = (nr.0.as_str(), nr.1.as_str());
                                    // find ids for names
                                    let ida = id2name
                                        .iter()
                                        .find(|(_, s)| s.as_str() == na)
                                        .map(|(k, _v)| *k);
                                    let idb = id2name
                                        .iter()
                                        .find(|(_, s)| s.as_str() == nb)
                                        .map(|(k, _v)| *k);
                                    if let (Some(ia), Some(ib)) = (ida, idb) {
                                        let phi_nr = if let Some(&p) = phase_map.get(&(ia, ib)) {
                                            p
                                        } else if let Some(&p) = phase_map.get(&(ib, ia)) {
                                            -p
                                        } else {
                                            continue;
                                        };
                                        let diff = {
                                            let mut d = ((cpv - phi_nr) + std::f64::consts::PI)
                                                % (2.0 * std::f64::consts::PI);
                                            if d < 0.0 {
                                                d += 2.0 * std::f64::consts::PI;
                                            }
                                            d -= std::f64::consts::PI;
                                            d.to_degrees().abs()
                                        };
                                        if cli.pretty {
                                            writeln!(out, "Fixed-redundant match in tri ({},{},{}): cp={:.3} deg, phi({}-{})={:.3} deg, |diff|={:.3} deg", an,bn,cn, cpv.to_degrees(), na, nb, phi_nr.to_degrees(), diff)?;
                                        }
                                        report_fixed.push(serde_json::json!({"tri":[an,bn,cn],"cp_deg":cpv.to_degrees(),"nr_pair":[na,nb],"phi_deg":phi_nr.to_degrees(),"diff_deg":diff}));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(map) = obj.as_object_mut() {
                    if let Some(diag) = map
                        .get_mut("diagnostics")
                        .and_then(|d| d.as_object())
                        .cloned()
                    {
                        let mut d = diag;
                        if !report_fixed.is_empty() {
                            d.insert(
                                "redundant_fixed".to_string(),
                                serde_json::Value::Array(report_fixed),
                            );
                        }
                        map.insert("diagnostics".to_string(), serde_json::Value::Object(d));
                    }
                }
            }
            // (threshold-based redundant diagnosis removed; use fixed redundant groups if provided)
            if let Some(arr) = worst_json {
                if let Some(map) = obj.as_object_mut() {
                    if let Some(diag) = map
                        .get_mut("diagnostics")
                        .and_then(|d| d.as_object())
                        .cloned()
                    {
                        let mut d = diag;
                        d.insert("closure_worst".to_string(), serde_json::Value::Array(arr));
                        map.insert("diagnostics".to_string(), serde_json::Value::Object(d));
                    }
                }
            }
            if cli.dump_baseline {
                if let Some(map) = obj.as_object_mut() {
                    map.insert(
                        "baselines".to_string(),
                        serde_json::Value::Array(baselines_json),
                    );
                }
            }
            if !cli.pretty {
                write_json_line(&mut *out, &obj)?;
            }
        }
    }
    sol_f.flush()?;
    phase_f.flush()?;
    bln_f.flush()?;
    // スムージングの適用と後処理（--cor モード）
    if smooth_kind != SmoothKind::None {
        // series を平滑化
        let win_n = win_solutions.len();
        if win_n == 0 {
            return Ok(());
        }
        let ant_n = win_solutions[0].tau.len();
        // MA: 中心窓（端は可変幅）。SG: 局所最小二乗（端は可変窓）
        let wlen = cli.smooth_len.max(1);
        let poly = cli.smooth_poly.max(0);

        // 平滑化を適用
        let mut smoothed: Vec<WinSol> = win_solutions.clone();
        for ant in 0..ant_n {
            let tau_series: Vec<f64> = win_solutions.iter().map(|w| w.tau[ant]).collect();
            let rate_series: Vec<f64> = win_solutions.iter().map(|w| w.rate[ant]).collect();
            let tau_s = match smooth_kind {
                SmoothKind::MA => smooth_ma(&tau_series, wlen),
                SmoothKind::SG => smooth_sg(&tau_series, wlen, poly),
                SmoothKind::None => tau_series,
            };
            let rate_s = match smooth_kind {
                SmoothKind::MA => smooth_ma(&rate_series, wlen),
                SmoothKind::SG => smooth_sg(&rate_series, wlen, poly),
                SmoothKind::None => rate_series,
            };
            for i in 0..win_n {
                smoothed[i].tau[ant] = tau_s[i];
                smoothed[i].rate[ant] = rate_s[i];
            }
        }

        // バイナリ solutions_smooth.bin を必要に応じて出力
        let so = cli.smooth_output.to_lowercase();
        if so == "smooth" || so == "both" {
            let sol_path_smooth = out_dir.join("solutions_smooth.bin");
            let mut sf = BufWriter::new(File::create(&sol_path_smooth)?);
            sf.write_all(b"gsol")?; // magic
            write_u32_le(&mut sf, 1)?; // version
            write_u32_le(&mut sf, win_n as u32)?; // num_windows
            write_u32_le(&mut sf, ant_n as u32)?; // num_ant
            for (i, w) in smoothed.iter().enumerate() {
                write_i32_le(&mut sf, i as i32)?;
                write_i64_le(&mut sf, w.unix_sec)?;
                write_f32_le(&mut sf, w.len_s)?;
                for v in &w.tau {
                    write_f64_le(&mut sf, *v)?;
                }
                for v in &w.rate {
                    write_f64_le(&mut sf, *v)?;
                }
            }
        }

        // テキスト出力（smoothed 値）
        if !cli.no_stdout || cli.output.is_some() {
            if cli.pretty {
                // Antenna mapping once
                let mapping = ant_names
                    .iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect::<Vec<_>>()
                    .join(", ");
                eprintln!("# Antennas: {}", mapping);
                for w in smoothed.iter() {
                    writeln!(
                        out,
                        "t_idx={} utc={} len_s={:.3} (smoothed)",
                        w.t_idx, w.utc, w.len_s
                    )?;
                    writeln!(
                        out,
                        "idx  name                tau [s]         rate [s/s]        phase [deg]"
                    )?;
                    writeln!(
                        out,
                        "---- ------------------- --------------- ---------------"
                    )?;
                    for ant in 0..ant_n {
                        let name = ant_names
                            .get(&{ ant })
                            .cloned()
                            .unwrap_or_else(|| "?".to_string());
                        let mark = if ant == cli.reference { " (ref)" } else { "" };
                        writeln!(
                            out,
                            "{:<4}{:<19}{:>15.6e} {:>15.6e} {:>15.3}",
                            ant,
                            format!("{}{}", name, mark),
                            w.tau[ant],
                            rate_to_ss(w.rate[ant], obs_freq_hz),
                            w.phase[ant].to_degrees()
                        )?;
                    }
                }
            } else if cli.plain {
                for w in &smoothed {
                    let tau_str = w
                        .tau
                        .iter()
                        .map(|v| format!("{:.9e}", v))
                        .collect::<Vec<_>>()
                        .join(",");
                    let rate_str = w
                        .rate
                        .iter()
                        .map(|v| format!("{:.9e}", rate_to_ss(*v, obs_freq_hz)))
                        .collect::<Vec<_>>()
                        .join(",");
                    writeln!(
                        out,
                        "t_idx={} utc={} len_s={:.3} tau_s=[{}] rate_ss=[{}] phase_rad={:?} (smoothed)",
                        w.t_idx, w.utc, w.len_s, tau_str, rate_str, w.phase
                    )?;
                }
            } else {
                for w in &smoothed {
                    let rate_ss: Vec<f64> =
                        w.rate.iter().map(|v| rate_to_ss(*v, obs_freq_hz)).collect();
                    let antennas_json: Vec<serde_json::Value> = w
                        .tau
                        .iter()
                        .enumerate()
                        .map(|(idx, &tau)| {
                            let name = ant_names
                                .get(&{ idx })
                                .cloned()
                                .unwrap_or_else(|| "?".to_string());
                            serde_json::json!({
                                "id": idx,
                                "name": name,
                                "tau_s": tau,
                                "phase_rad": w.phase[idx],
                                "rate_hz": w.rate[idx],
                                "rate_s_per_s": rate_ss[idx],
                            })
                        })
                        .collect();
                    write_json_line(
                        &mut *out,
                        &serde_json::json!({
                            "t_idx": w.t_idx,
                            "utc": w.utc,
                            "tau_s": w.tau,
                            "phase_rad": w.phase,
                            "global_fit": w.diagnostics,
                            "rate_s_per_s": rate_ss,
                            "rate_hz": w.rate,
                            "observing_frequency_hz": obs_freq_hz,
                            "win_len_s": w.len_s,
                            "reference": cli.reference,
                            "antennas": antennas_json,
                            "smoothed": true
                        }),
                    )?;
                }
            }
        }
    }

    // 簡易構造フィット（3局のみ対応の骨格）：double（core+1点）
    // Time-series structure fit (double) over all windows for 3 antennas
    if cli.fit_model.to_lowercase() == "double" && num_ant == 3 && !fit_obs_closure.is_empty() {
        let to_rad = std::f64::consts::PI / (180.0 * 3600.0 * 1000.0);
        let range = cli.fit_range_mas * to_rad;
        let grid = cli.fit_grid.max(3);
        let wrap = |x: f64| -> f64 {
            let mut y = (x + std::f64::consts::PI) % (2.0 * std::f64::consts::PI);
            if y < 0.0 {
                y += 2.0 * std::f64::consts::PI;
            }
            y - std::f64::consts::PI
        };
        let mut best = (f64::INFINITY, 0.0f64, 0.0f64, 0.0f64);
        for ix in 0..grid {
            for iy in 0..grid {
                for &a in &[0.05, 0.1, 0.2, 0.3, 0.5] {
                    let dl = -range + 2.0 * range * (ix as f64) / (grid as f64 - 1.0);
                    let dm = -range + 2.0 * range * (iy as f64) / (grid as f64 - 1.0);
                    let mut cost = 0.0;
                    for i in 0..fit_obs_closure.len() {
                        let (u01, v01) = fit_uv_01[i];
                        let (u12, v12) = fit_uv_12[i];
                        let (u20, v20) = fit_uv_20[i];
                        let ph = |u: f64, v: f64| -2.0 * std::f64::consts::PI * (u * dl + v * dm);
                        let v01 = C64::<f64>::new(1.0, 0.0)
                            + C64::<f64>::new(0.0, ph(u01, v01)).exp() * a;
                        let v12 = C64::<f64>::new(1.0, 0.0)
                            + C64::<f64>::new(0.0, ph(u12, v12)).exp() * a;
                        let v20 = C64::<f64>::new(1.0, 0.0)
                            + C64::<f64>::new(0.0, ph(u20, v20)).exp() * a;
                        let cp_mod = (v01 * v12 * v20).arg();
                        let d = wrap(cp_mod - fit_obs_closure[i]);
                        cost += 1.0 - d.cos();
                    }
                    if cost < best.0 {
                        best = (cost, dl, dm, a);
                    }
                }
            }
        }
        if !cli.no_stdout {
            let mas = |x: f64| x * (180.0 * 3600.0 * 1000.0) / std::f64::consts::PI;
            println!(
                "#FIT double: dl={:.3} mas dm={:.3} mas a={:.3} cost={:.3}",
                mas(best.1),
                mas(best.2),
                best.3,
                best.0
            );
        }
    }

    Ok(())
}

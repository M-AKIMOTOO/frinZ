use anyhow::Result;
use clap::{CommandFactory, Parser};
use diagnostics::DiagnosticsArgs;
use std::path::PathBuf;
use std::time::Instant;

mod diagnostics;
mod known_pulsar;
mod shared;
mod unknown_pulsar;

#[derive(Parser, Debug)]
#[command(
    name = "pulsar_gating",
    version,
    about = "GICO3 出力の .cor 相関データを解析し、パルサー信号を抽出するゲーティングツール",
    long_about = "GICO3 が出力した .cor 相関データを読み込み、周波数チャネル毎のスペクトルを時間方向に並べた行列を構築します。\n\
    オプションで分散補正（DM）を適用した後に折り畳み処理（fold）を行い、オンパルス／オフパルスの推定、\n\
    各種時系列やスペクトルのプロット、レポート出力を実施します。\n\
    frinZ は .cor を解析するツールです。",
    after_help = "使用例:\n\
  周期・DM 未知で探索:\n\
    pulsar_gating --input data/example.cor\n\
\n\
  周期既知、DM 既知で解析:\n\
    pulsar_gating --input data/example.cor --period 0.714520 --dm 26.833 --bins 256\n\
\n\
  周期・DM を振ってゲートの変動と固定ゲートの時間変動を計算:\n\
    pulsar_gating --input data/example.cor --period 0.714520 --dm 26.833 \\\n\
      --period-grid 0.7144:0.7146:9 --dm-grid 20:34:8 --noise-block-seconds 30"
)]
struct Cli {
    /// 入力する .cor ファイルのパス
    #[arg(
        long,
        value_name = "FILE",
        help = "GICO3 出力の .cor 相関データファイルを指定します。",
        long_help = "GICO3 出力の .cor 相関データファイルを指定します。ファイルパスは絶対パス・相対パスいずれでも構いません。\n\
        出力は入力ファイルと同じディレクトリ直下の frinZ/pulsar_gating/ に保存されます。"
    )]
    input: PathBuf,

    /// パルサーの回転周期 [秒]
    #[arg(
        long,
        value_name = "SECONDS",
        help = "既知のパルサー周期を指定します（任意指定）。未指定の場合は未知モードで解析します。",
        long_help = "既知のパルサーの回転周期（秒単位）です。観測時刻系における見かけの周期を指定してください。カタログの重心系周期をそのまま用いると位相ずれが生じる場合があります。\n\
        未指定の場合は周期未知モードとして解析フローを切り替えます。"
    )]
    period: Option<f64>,

    /// 分散測定量 DM [pc cm^-3]
    #[arg(
        long,
        value_name = "DM",
        help = "周波数チャネル間の遅延を補正するための分散測定量（任意指定）。",
        long_help = "周波数チャネル間の分散遅延を補正する DM（pc cm^-3）です。周期探索時にも固定値として使用します。\n\
        周期・DM の両方を省略すると探索します。周期だけを指定すると DM 補正を省略します。"
    )]
    dm: Option<f64>,

    /// 指定された周期に対して DM を探索する。
    #[arg(long, requires = "period", conflicts_with = "dm")]
    estimate_dm: bool,

    /// 折り畳み時の位相ビン数 [-]
    #[arg(
        long,
        default_value_t = 128,
        help = "折り畳みプロフィールの位相ビン数です（3以上、初期値128）。",
        long_help = "折り畳み後のパルスプロフィールを分割する位相ビン数です。値を増やすと時間分解能が上がる一方で、\n\
        各ビンに含まれるサンプル数が減るためノイズが増える可能性があります。"
    )]
    bins: usize,

    /// 冒頭からスキップするセクター数 [PP]
    #[arg(
        long,
        default_value_t = 0,
        help = "先頭から無視するセクター（PP）の数です。",
        long_help = "先頭から処理対象外とするセクター（PP）の数です。立ち上がりの不安定区間を除外したい場合に利用してください。\n\
        1 セクターは .cor ヘッダー内の number_of_sector で定義された単位です。"
    )]
    skip: u32,

    /// 使用する最大セクター数（0 で全区間） [PP]
    #[arg(
        long,
        default_value_t = 0,
        help = "解析に使用するセクター数の上限を設定します（0 で全区間）。",
        long_help = "解析に使用するセクター数（PP）の上限を設定します。0 を指定するとファイル内の全セクターを読み込みます。\n\
        途中までのデータだけで評価したい場合に短い値を指定してください。"
    )]
    length: u32,

    /// オンパルスに割り当てる位相ビン割合 [-]
    #[arg(
        long,
        default_value_t = 0.1,
        help = "折り畳み後にオンパルスと見なす位相ビン数の割合です。",
        long_help = "折り畳み後のパルスプロフィールから自動的にオンパルス領域を推定する際、全ビン数に対してどの程度の割合を\n\
        オンパルスとみなすかを指定します。典型的には 0.05 ～ 0.2 程度が利用されます。"
    )]
    on_duty: f64,

    /// delay-rate 抽出で使う振幅しきい値
    #[arg(
        long,
        value_name = "THRESHOLD",
        help = "delay-rate 平面で抽出する最小振幅（省略時は最大振幅の 1/2）。",
        long_help = "周期探索補助のため、delay-rate 平面から amplitude がこの値以上の点だけを抽出します。\n\
        未指定時は最大振幅の1/2から自動調整します。明示した値は変更しません。"
    )]
    amp_threshold: Option<f64>,

    /// 詳細な中間CSV/PNG出力を有効化
    #[arg(
        long,
        default_value_t = false,
        help = "詳細な中間生成物（CSV/PNG）を出力します（既定: 無効）。",
        long_help = "実行速度を優先するため、既定では必要最小限の出力のみを生成します。\n\
        このオプションを指定すると、詳細な中間生成物（CSV/PNG）も出力します。"
    )]
    full_output: bool,

    #[command(flatten)]
    diagnostics: DiagnosticsArgs,
}

fn main() -> Result<()> {
    if std::env::args_os().len() == 1 {
        Cli::command().print_help()?;
        println!();
        return Ok(());
    }
    let cli = Cli::parse();
    let Cli {
        input,
        period,
        dm,
        estimate_dm,
        bins,
        skip,
        length,
        on_duty,
        amp_threshold,
        full_output,
        diagnostics,
    } = cli;
    diagnostics.validate(on_duty)?;
    let start = Instant::now();

    match period {
        Some(period) => {
            let args = known_pulsar::KnownArgs {
                input,
                period,
                dm,
                bins,
                skip,
                length,
                on_duty,
                full_output,
            };
            known_pulsar::run(args, estimate_dm, diagnostics)
        }
        None => {
            let args = unknown_pulsar::UnknownArgs {
                input,
                dm,
                bins,
                skip,
                length,
                on_duty,
                amp_threshold,
                full_output,
            };
            unknown_pulsar::run(args, diagnostics)
        }
    }?;
    eprintln!(
        "[pulsar_gating] Finished in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_supports_either_parameter_known() {
        let cli = Cli::try_parse_from(["pulsar_gating", "--input", "x.cor", "--dm", "12"]).unwrap();
        assert_eq!((cli.period, cli.dm), (None, Some(12.0)));
        let parse = |args: &[&str]| {
            Cli::try_parse_from(
                ["pulsar_gating", "--input", "x.cor"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&["--estimate-dm"]).is_err());
        assert!(
            parse(&["--period", "0.714", "--estimate-dm"])
                .unwrap()
                .estimate_dm
        );
        assert!(parse(&["--period", "0.714", "--estimate-dm", "--dm", "12"]).is_err());
    }
}

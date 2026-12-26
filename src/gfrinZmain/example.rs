pub fn print_examples() {
    let txt = r#"
gfrinZ   VLBI グローバル・フリンジフィッティング

■ まず3局の同時観測を10秒ごとに解析する

  gfrinZ --reference 0 --length 10 \
    --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor --pretty

  gfrinZ --reference 0 --length 10 --loop 12 \
    --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor \
    --dump-baseline --output solutions.jsonl --out-dir results

  gfrinZ --cor 0:1:AB.cor 1:2:BC.cor --length 10 --global-only

--global-only は最初の窓の基線ピークと局解を表示し、バイナリを作成しません。
通常の --cor でも同じグローバル推定を行います。--length 0 は --skip 後の
共通セクタ数を全て使います。--loop 0 は完全に収まる窓をすべて解析します。
局番号は 0 からの連番を推奨します。--antennas を省くと最大局番号 + 1 です。
基準局を含む全局が有効な基線で連結していれば、欠損基線があっても使えます。

■ 解の定義と方法

Schwab & Cotton (1983), AJ 88, 688–694, §§III–V および付録に基づきます。
窓の先頭セクタを t=0、ベースバンドのチャンネル0を f=0 とします。
局 a の位相を ψa(t,f) = phase_rad[a] + 2π(rate_hz[a] t + tau_s[a] f)
とし、A:B の観測位相から天体モデル位相を引いた値を ψA − ψB に合わせます。
基準局の3量は0です。rate_s_per_s は rate_hz を観測周波数で割った値です。

1. 式(15)(16)に従い、基準局への直接経路と他局を経由する2・3基線の経路を
   同じ時刻・周波数で位相合成し、2次元FFTのピークを局ごとの初期値にします。
   直接の経路が得られない場合は、解が得られた隣接局から初期値を引き継ぎます。
2. 各基線の元の周波数分解能と記録時刻で式(12)の S3 を計算します。
   観測と予測の単位複素数の差の二乗を重み付きで合計し、基準局を除く全局の
   位相・レート・遅延を修正Newton法と直線探索で同時に調整します。
   振幅ゲインは推定しません。基線ごとの独立ピークは比較・診断用です。

入力は全基線で同じ窓の全セクタの開始時刻と観測周波数原点を揃えてください。
チャンネル間隔は最小間隔の整数倍に対応します。チャンネル0、振幅0、無効値、
RFIマスクに該当する点は除外します。遅延・レートを決めるには異なる周波数と
時刻の観測が必要です。--auto-flip header は複数基線の局名から逆順を検出し、
必要な場合に複素共役を取ります。単一基線ではファイルの局順で指定してください。

■ 探索範囲、補正、重み

  gfrinZ --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor --length 30 \
    --delay-window -128 128 --rate-window -0.2 0.2 --rate-padding 8 \
    --rfi 100,120 --bandpass-bl 0-1:AB.bin --max-iter 30 --pretty

--delay-window は最大サンプリング速度でのサンプル数、--rate-window は Hz。
ともに基準局に対する局のFFT初期探索に使います。反復解を範囲内に固定しません。
--no-search は初期の遅延・レートを0にします。既知の局解がある場合に使えます。
--bandpass は全基線共通、--bandpass-bl は基線個別の複素バンドパスです。

  gfrinZ --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor --length 10 \
    --source-model 0:1:MAB.cor 0:2:MAC.cor 1:2:MBC.cor \
    --antenna-weight 0:1 1:0.8 2:1.5 --output solutions.jsonl

天体モデルの既定は位相中心の単位点源です。--source-model は対応する観測と
同一グリッド上の複素モデル可視度を .cor で指定します。指定した A:B の向きを
使います。S3 の各点の重みは局重みの積 × モデル振幅の二乗です。局重みの既定は1。
--robust huber または tukey は独立ピークの局差から外れた基線を追加で減量します。
--bw-weight と --crlb-weight は独立ピークの診断とロバスト処理で使います。

  gfrinZ --cor 0:1:AB.cor 0:2:AC.cor 1:2:BC.cor --length 10 \
    --model solutions.jsonl --no-search --output refined.jsonl

--model は局ごとの既知解を事前に除去し、最後に加算します。各行に tau_s[],
rate_hz[]、任意で phase_rad[] と窓番号 t_idx を指定します。窓の開始時刻と
周波数原点を揃えてください。天体の構造を表す --source-model と併用できます。

■ 出力と確認

--cor では各窓の基線ピークと局解を表で表示します。--pretty で詳細診断を追加します。
基線の Amp と Noise は相関振幅とノイズレベル [%]、Phase はFFTピーク位相 [deg] です。
局の Delay [ns]、Rate [Hz, s/s]、Phase [deg] は基準局に対する推定値です。
--plain は簡易表示、--json または --output FILE.jsonl は1窓1行の JSONL です。
--input は従来どおり JSONL が既定です。
global_fit の paths は各局のFFTに合成した経路数、samples は使用した観測点数、
initial_mean_s3 と mean_s3 は初期と最終の S3 を重みの合計で割った値です。
converged は反復の収束を示します。低S/Nでの検出の保証にはなりません。
窓長や探索範囲を変えて局解の安定性や基線のクロージャーも確認してください。
--json --dump-baseline で基線ごとの snr、amplitude_percent、noise_percent、
fringe_phase_deg などを baselines に保存します。diagnostics 内の cond と dof は
独立ピークの局差行列に対する値です。--closure-top 5 で上位の三角形を表示します。

保存先は --out-dir または最初の入力ファイルの親ディレクトリ内の gfrinZ/ です。
solutions.bin は従来の遅延・レート、phases.bin は同じ局順の位相 [rad]、
baselines.bin は比較用の基線ピークです。--no-stdout で標準出力を抑制します。
--smooth ma または --smooth sgolay は時間方向に遅延とレートを平滑化します。
位相と global_fit は各窓の元の値です。--smooth-output both で平滑化後の
solutions_smooth.bin も保存します。

■ 基線推定値しかない場合

  gfrinZ --reference 0 --input baseline.jsonl --pretty

  {"a":0,"b":1,"t_idx":0,"tau_s":1.2e-8,"rate_hz":-0.015,"snr":18.2}
  {"a":0,"b":2,"t_idx":0,"tau_s":1.1e-8,"rate_hz":-0.016,"snr":12.0}
  {"a":1,"b":2,"t_idx":0,"tau_s":-1e-9,"rate_hz":-0.001,"snr":9.0}

--input は既存の基線推定値を重み付き線形最小二乗で集約するモードです。
位相がある場合は phase_rad または phase_deg を指定できます。時刻・周波数ごとの
複素可視度を含まないので、このモードではグローバルFFTと S3 の反復を行いません。
"#;
    println!("{txt}");
}

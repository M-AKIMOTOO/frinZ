# frinZ 解析の回帰試験

比較基準は変更開始時の作業ツリー。既存の未コミット変更を含む。旧版と新版は同じ環境で GUI を無効にした開発用ビルドを使用した。リリース版の速度試験とは別に実行した。

[SHA-256 記録](frinz-cli-sha256.json) の binaries は旧版、新版の順。inputs は入力全体のハッシュ。95 ケースの終了コード、標準出力、標準エラー、出力ファイル名と内容は一致し、共通の結果を matching_result に保存した。引数中の入力パスはプロジェクト相対に変換した。画像はフォントや描画環境の影響を受ける。

- cor 直下の 35 ファイルについて先頭最大 16 セクターの通常出力を比較した。その他のケースは主に 2026019025900 の X 帯を使用した。
- 長いオプション名 59 種を含む。87 ケースが正常終了し、8 ケースは欠損ファイル、較正窓不足、不正な基線構成などを検出した。閉合位相と汚染モデル減算は異常系のみ。全引数の組み合わせは対象外。
- msb は別試験。旧版は描画時に停止したため、書き込み済みの結合 cor の SHA-256 を比較した。新版では PNG 作成と正常終了も確認した。
- ハッシュ一致で確認できるのは再現性。解析の精度は既知の遅延、レート、位相、雑音を与えたライブラリ試験で検証する。実観測の真値や系統誤差の上限は未確定。

## 再実行

この記録はPNG保存の高速化より前に取得した。以前のPNGのSHA-256と照合するときは `FRINZ_PNG_MODE=legacy` を指定する。現在の標準設定では圧縮方法と減色の有無が変わるため、[描画試験](frinz-plots.md)で減色前のRGB画素を比較する。

比較する二つのバイナリを別々の場所に保存し、リポジトリ直下で実行する。Python 3.11 以降を使用。入力を一時領域にコピーして実行する。下の MSB_SHA256 は今回のデータ用。

```sh
FRINZ_PNG_MODE=legacy MSB_SHA256=e01288aaf38ed577f848ab23d7af5f9fcc656e1ab4501fb3a09493d3ee985867 \
python3 tools/check_frinz_cli.py /path/to/old/frinZ /path/to/new/frinZ target/cli-report.json
cargo test --workspace
cargo test -p frinZ --lib --no-default-features --features precise-noise
cargo test --release -p frinZ --lib --no-default-features compare_observed_planes -- --ignored --nocapture
```

最後の試験では各ファイルの先頭最大 256 セクターを使い、レート軸のパディングを 2 倍にして逐次版と自動並列版の逆 FFT 出力を全要素比較する。時間は逆 FFT 部分のみ。

## 数値と互換性

標準ビルドは雑音集計を従来の単精度で行う。積算の丸め誤差を抑える場合は `cargo build --release -p frinZ --bin frinZ --no-default-features --features precise-noise` を使う。雑音と SNR の出力が変わり得る。

弱信号の二次補間では曲率の大きさに応じて特異性を判定するため、以前は補間されなかったピークの位置が変わり得る。スキャン補正表は `2026/019 02:59:00,0.25,1,-2` と従来の空白区切りに対応する。適用区間は開始時刻を含み、終了時刻を含まない。小数秒を維持し、非有限値、空の CSV 項目、範囲外の積分時間を拒否する。

//! End-to-end regression tests. Build .cor streams independently of the reader.
use num_complex::Complex64;
use serde_json::Value;
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::tempdir;

fn write_cor(path: &Path, a: usize, b: usize, signal: impl Fn(usize, usize) -> Complex64) {
    let mut bytes = vec![0; 256];
    bytes[..4].copy_from_slice(&[0x83, 0xf9, 0xa2, 0x3e]);
    bytes[12..16].copy_from_slice(&64_000_000_i32.to_le_bytes());
    bytes[16..24].copy_from_slice(&8.192e9_f64.to_le_bytes());
    bytes[24..28].copy_from_slice(&64_i32.to_le_bytes());
    bytes[28..32].copy_from_slice(&32_i32.to_le_bytes());
    bytes[32] = b'A' + a as u8;
    bytes[80] = b'A' + b as u8;
    for r in 0..32 {
        let mut sector = [0u8; 128];
        sector[..4].copy_from_slice(&(1_700_000_000 + r as i32).to_le_bytes());
        sector[112..116].copy_from_slice(&1.0_f32.to_le_bytes());
        bytes.extend(sector);
        for k in 0..32 {
            let z = signal(r, k);
            bytes.extend((z.re as f32).to_le_bytes());
            bytes.extend((z.im as f32).to_le_bytes());
        }
    }
    fs::write(path, bytes).unwrap();
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gfrinZ"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn stdout(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn station(a: usize, r: usize, k: usize) -> f64 {
    [0., -2.6, 1.4][a]
        + TAU * ([0., 0.118, -0.072][a] * r as f64 + [0., -56.7e-9, 81.9e-9][a] * (k as f64 * 1e6))
}

#[test]
fn fits_native_cor_with_source_model_flags_reversed_header_and_prior() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let model = |r: usize, k: usize| {
        Complex64::from_polar(
            if k == 30 { 0. } else { 0.6 + k as f64 / 32. },
            0.9 + 0.21 * k as f64 + 0.43 * r as f64,
        )
    };
    // The first file is BA, though the command requests AB.
    for (file, a, b) in [("ba.cor", 1, 0), ("ac.cor", 0, 2), ("bc.cor", 1, 2)] {
        write_cor(&root.join(file), a, b, |r, k| {
            if (7..=10).contains(&k) {
                return Complex64::new(0., 1e4);
            }
            let z = Complex64::from_polar(1., station(a, r, k) - station(b, r, k));
            if a == 1 && b == 0 {
                z * model(r, k).conj()
            } else {
                z
            }
        });
    }
    write_cor(&root.join("sky.cor"), 0, 1, model);
    let args = [
        "--cor",
        "0:1:ba.cor",
        "0:2:ac.cor",
        "1:2:bc.cor",
        "--source-model",
        "0:1:sky.cor",
        "--antenna-weight",
        "1:1.2",
        "--length",
        "16",
        "--rfi",
        "7,10",
        "--rate-window",
        "-0.25",
        "0.25",
        "--delay-window",
        "-12",
        "12",
        "--dump-baseline",
        "--json",
    ];
    let result = stdout(run(root, &args));
    let windows: Vec<Value> = result
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(windows.len(), 2);
    for (i, w) in windows.iter().enumerate() {
        assert_eq!(w["global_fit"]["converged"], true);
        assert_eq!(w["global_fit"]["samples"], (27 * 3 - 1) * 16);
        assert!(w["global_fit"]["mean_s3"].as_f64().unwrap() < 1e-12);
        assert_eq!(w["diagnostics"]["sign_flips"], serde_json::json!([[0, 1]]));
        for a in 0..3 {
            let phase_err = w["phase_rad"][a].as_f64().unwrap() - station(a, 16 * i, 0);
            assert!(phase_err.cos() > 1.0 - 1e-12);
            assert!((w["tau_s"][a].as_f64().unwrap() - [0., -56.7e-9, 81.9e-9][a]).abs() < 1e-14);
            assert!((w["rate_hz"][a].as_f64().unwrap() - [0., 0.118, -0.072][a]).abs() < 1e-8);
        }
    }
    assert!(!root.join("frinZ/gfrinZ/results.jsonl").exists());
    for (file, column, field) in [
        ("solutions", "phase_rad", "phase_rad"),
        ("solutions", "tau_s", "tau_s"),
        ("solutions", "rate_hz", "rate_hz"),
    ] {
        let text =
            fs::read_to_string(root.join(format!("frinZ/gfrinZ/A_B_C_2023318221320_{file}.tsv")))
                .unwrap();
        let mut lines = text.lines();
        let index = lines
            .next()
            .unwrap()
            .split('\t')
            .position(|name| name == column)
            .unwrap();
        for window in &windows {
            for id in 0..3 {
                let row = lines.next().unwrap().split('\t').collect::<Vec<_>>();
                assert_eq!(row[5].parse::<usize>().unwrap(), id);
                let value = row[index].parse::<f64>().unwrap();
                let expected = window[field][id].as_f64().unwrap();
                assert!((value - expected).abs() <= expected.abs() * 1e-15);
            }
        }
        assert!(lines.next().is_none());
    }
    fs::write(root.join("prior.jsonl"), result).unwrap();
    let mut replay = args.to_vec();
    replay.extend(["--model", "prior.jsonl", "--reference", "1", "--no-search"]);
    for line in stdout(run(root, &replay)).lines() {
        let w: Value = serde_json::from_str(line).unwrap();
        assert_eq!(w["phase_rad"][1], 0.0);
        assert!((w["tau_s"][2].as_f64().unwrap() - 138.6e-9).abs() < 1e-14);
        assert!(w["global_fit"]["mean_s3"].as_f64().unwrap() < 1e-12);
    }
}

#[test]
fn global_only_solves_two_station_phase_and_suppresses_auto_save() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    write_cor(&root.join("ab.cor"), 0, 1, |_, _| {
        Complex64::from_polar(1., TAU / 6.)
    });
    let text = stdout(run(root, &["--cor", "0:1:ab.cor", "--global-only"]));
    assert!(
        text.contains("converged=true") && text.contains("-60.000"),
        "{text}"
    );
    assert!(!root.join("gfrinZ").exists());
    assert!(!root.join("frinZ").exists());
    let args = ["--cor", "0:1:ab.cor", "--length", "16"];
    let table = stdout(run(root, &args));
    let saved = root.join("frinZ/gfrinZ");
    assert!(!saved.join("results.txt").exists());
    assert!(!saved.join("phases.tsv").exists());
    for (file, count) in [("solutions", 4), ("baseline", 2), ("fit", 2)] {
        assert!(!saved.join(format!("{file}.bin")).exists());
        let data = fs::read_to_string(saved.join(format!("A_B_2023318221320_{file}.tsv"))).unwrap();
        let mut rows = data.lines();
        let header = rows.next().unwrap();
        assert!(header.starts_with("t_idx\tutc\tunix_sec\tlength_s\treference\t"));
        assert_eq!(rows.clone().count(), count);
        assert!(rows.all(|row| row.split('\t').count() == header.split('\t').count()));
    }
    assert_eq!(table.matches("Baseline (FFT)").count(), 2);
    for label in [
        "Amp [%]",
        "Noise [%]",
        "SNR",
        "Phase [deg]",
        "Delay [ns]",
        "Rate [s/s]",
        "(ref)",
        "-60.000",
    ] {
        assert!(table.contains(label), "{table}");
    }
    let mut smooth = args.to_vec();
    smooth.extend(["--smooth", "ma", "--dump-baseline"]);
    let table = stdout(run(root, &smooth));
    assert_eq!(table.matches("Smoothed antenna").count(), 2);
    let mut quiet = smooth.clone();
    quiet.extend([
        "--no-stdout",
        "--out-dir",
        "custom",
        "--smooth-output",
        "both",
    ]);
    assert!(stdout(run(root, &quiet)).is_empty());
    assert!(!root.join("custom/results.txt").exists());
    let raw = fs::read_to_string(root.join("custom/A_B_2023318221320_solutions.tsv")).unwrap();
    let smoothed =
        fs::read_to_string(root.join("custom/A_B_2023318221320_solutions_smooth.tsv")).unwrap();
    assert_eq!(raw.lines().next(), smoothed.lines().next());
    assert_eq!(smoothed.lines().count(), 5);
    smooth.extend(["--output", "fit.jsonl"]);
    assert!(stdout(run(root, &smooth)).is_empty());
    let records = fs::read_to_string(root.join("fit.jsonl")).unwrap();
    assert_eq!(records.lines().count(), 2);
    for line in records.lines() {
        let w: Value = serde_json::from_str(line).unwrap();
        let p = &w["baselines"][0];
        assert!(p["amplitude_percent"].as_f64().unwrap() > 0.);
        assert!(p["noise_percent"].as_f64().unwrap() >= 0.);
        assert!(
            (p["fringe_phase_deg"].as_f64().unwrap() - 60.).abs() < 0.01,
            "{p}"
        );
    }
}

#[test]
fn separate_scans_and_baselines_share_one_directory() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let saved = root.join("frinZ/gfrinZ");
    for scan in ["2023262102100_x", "2023262102300_x"] {
        let mut args = vec!["--cor".to_owned()];
        for (a, b, pair) in [(0, 2, "A_C"), (0, 1, "A_B"), (1, 2, "B_C")] {
            let name = format!("{pair}_{scan}.cor");
            write_cor(&root.join(&name), a, b, |_, _| Complex64::new(1., 0.));
            args.push(format!("{a}:{b}:{name}"));
        }
        stdout(run(
            root,
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        for suffix in ["solutions", "fit"] {
            assert!(saved.join(format!("A_B_C_{scan}_{suffix}.tsv")).is_file());
        }
        for pair in ["A_B", "A_C", "B_C"] {
            let text =
                fs::read_to_string(saved.join(format!("{pair}_{scan}_baseline.tsv"))).unwrap();
            assert!(text.lines().count() > 1);
            for row in text.lines().skip(1) {
                assert_eq!(
                    row.split('\t')
                        .skip(7)
                        .take(2)
                        .collect::<Vec<_>>()
                        .join("_"),
                    pair
                );
            }
        }
    }
    assert_eq!(fs::read_dir(saved).unwrap().count(), 10);
}

#[test]
fn rejects_truncation_and_sub_second_desynchronization() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    for (a, b, name) in [(0, 1, "ab.cor"), (0, 2, "ac.cor")] {
        write_cor(&root.join(name), a, b, |_, _| Complex64::new(1., 0.));
    }
    let args = ["--cor", "0:1:ab.cor", "0:2:ac.cor"];
    let mut payload = fs::read(root.join("ac.cor")).unwrap();
    payload[256 + 3 * (128 + 256) + 4] = 1;
    fs::write(root.join("ac.cor"), &payload).unwrap();
    let result = run(root, &args);
    assert!(
        !result.status.success() && String::from_utf8_lossy(&result.stderr).contains("timestamps")
    );
    payload.pop();
    fs::write(root.join("ac.cor"), &payload).unwrap();
    let result = run(root, &args);
    assert!(
        !result.status.success() && String::from_utf8_lossy(&result.stderr).contains("truncated")
    );
}

#[test]
fn legacy_jsonl_aggregation_handles_a_single_baseline() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    fs::write(
        root.join("baseline.jsonl"),
        r#"{"a":0,"b":1,"tau_s":1.3e-8,"rate_hz":0.123,"phase_deg":60}"#,
    )
    .unwrap();
    let table = stdout(run(root, &["--input", "baseline.jsonl", "--pretty"]));
    assert!(table.contains("-60.000"), "{table}");
    let json = stdout(run(root, &["--input", "baseline.jsonl"]));
    let v: Value = serde_json::from_str(&json).unwrap();
    assert!((v["tau_s"][1].as_f64().unwrap() + 1.3e-8).abs() < 1e-18);
    assert!((v["rate_hz"][1].as_f64().unwrap() + 0.123).abs() < 1e-14);
    assert!(v.get("global_fit").is_none());
}

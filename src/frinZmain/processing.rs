// Pipeline entry points retain explicit stage inputs to keep correction order visible.
#![allow(clippy::too_many_arguments)]
use std::borrow::Cow;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor};
use std::path::{Path, PathBuf};

use crate::analysis::AnalysisResults;
use chrono::{DateTime, Duration, Utc};
use ndarray::{Array, Array2, ArrayView2};
use num_complex::Complex;
type AnalysisPipelineResult = (
    AnalysisResults,
    Option<Array2<C32>>,
    Array2<C32>,
    Option<AnalysisResults>,
);

use crate::analysis::analyze_results;
use crate::args::Args;
use crate::bandpass::{apply_bandpass_correction, plot_bandpass_spectrum, read_bandpass_file};
use crate::contamination::{
    write_contamination_handoff, ContaminationPhaseCorrectionInput, ContaminationWindow,
};
use crate::fft::{
    apply_phase_correction_in_place_at_frequency, apply_phase_correction_in_place_at_times,
    cached_fft_plan, process_fft, process_fft_with_phase_correction_at_frequency, process_ifft,
};
use crate::fits_output::{write_fits_image, FitsAxis, FitsMetadata};
use crate::header::{available_cor_sectors, parse_header, CorHeader};
use crate::input_support::{open_input_data, open_input_data_copy_on_write};
use crate::norm_acf::NormAcfContext;
use crate::npy_output::{npz_sidecar_path, NamedNpz, NpyMeta};
use crate::output::{
    format_delay_output, format_delay_tsv_header, format_delay_tsv_row, format_freq_output,
    format_freq_tsv_header, format_freq_tsv_row, format_group_delay_tsv_header,
    generate_output_names, group_delay_fields, insert_product_before_processing_suffixes,
    output_header_info, write_complex_plane_tsv, PlaneAxis, GROUP_DELAY_COLUMNS, GROUP_DELAY_UNITS,
};
use crate::plot::{
    delay_plane, frequency_plane, plot_dynamic_spectrum_freq, plot_dynamic_spectrum_lag,
};
use crate::read::{
    calculate_sector_range, fringe_sector_interval, read_sector_metadata, read_sector_time_offsets,
    read_visibility_data, sector_epochs,
};
use crate::rfi::{detect_histogram_rfi, has_histogram_mode, parse_rfi_ranges, HistogramRfiResult};
use crate::search;
use crate::spike34m::{
    apply_spike_interval_residual_correction, detect_auto_spikes, read_all_spectra, SpikePeak,
};
use crate::stfft;
use crate::utils::{
    delay_rate_mask_bounds, in_delay_rate_mask, parse_flag_time, safe_arg, seconds_between,
    window_bounds,
};
type C32 = Complex<f32>;

pub fn frinz_output_dir(input_path: &Path, in_beam: bool) -> PathBuf {
    let mut output_dir = input_path
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join("frinZ");
    if in_beam {
        output_dir.push("inbeamVLBI");
    }
    output_dir
}

#[derive(Debug, Clone)]
struct ScanCorrection {
    start_time: DateTime<Utc>,
    end_time: DateTime<Utc>,
    delay: f32,
    rate: f32,
}

fn write_spectrum_npz(
    output_path: &Path,
    flag: &str,
    results: &AnalysisResults,
    fft_point: u32,
    pp: u32,
) -> Result<PathBuf, Box<dyn Error>> {
    let spectrum = results
        .freq_rate_spectrum
        .as_slice()
        .ok_or("freq_rate_spectrum is not contiguous")?;
    let axis: Vec<f64> = if results.freq_range.len() == spectrum.len() {
        results
            .freq_range
            .iter()
            .map(|value| *value as f64)
            .collect()
    } else {
        (0..spectrum.len()).map(|index| index as f64).collect()
    };
    let npz_path = npz_sidecar_path(output_path, flag);
    let real: Vec<f64> = spectrum.iter().map(|value| value.re as f64).collect();
    let imag: Vec<f64> = spectrum.iter().map(|value| value.im as f64).collect();
    let amplitude: Vec<f64> = spectrum.iter().map(|value| value.norm() as f64).collect();
    let phase_deg: Vec<f64> = spectrum
        .iter()
        .map(|value| crate::utils::safe_arg(value).to_degrees() as f64)
        .collect();
    let mut npz = NamedNpz::new(NpyMeta::new(flag, fft_point, pp));
    npz.add_f64_1d("frequency_mhz", &axis);
    npz.add_f64_1d("real", &real);
    npz.add_f64_1d("imag", &imag);
    npz.add_f64_1d("amplitude", &amplitude);
    npz.add_f64_1d("phase_deg", &phase_deg);
    npz.write(&npz_path)?;
    Ok(npz_path)
}

fn parse_scan_correct_file(path: &Path) -> Result<Vec<ScanCorrection>, Box<dyn Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut corrections = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 5 {
            eprintln!(
                "Warning: Skipping line with less than 5 columns in scan correct file: {}",
                line
            );
            continue;
        }

        let time_str = format!("{} {}", parts[0], parts[1]);
        let time_str_cleaned = time_str.replace(['/', ' ', ':'], "");
        let start_time = match parse_flag_time(&time_str_cleaned) {
            Some(t) => t,
            None => {
                eprintln!(
                    "Warning: Skipping invalid time format in scan correct file: {}",
                    time_str
                );
                continue;
            }
        };

        let duration_sec: f64 = match parts[2].parse() {
            Ok(d) => d,
            Err(_) => {
                eprintln!(
                    "Warning: Skipping invalid duration in scan correct file: {}",
                    parts[2]
                );
                continue;
            }
        };
        let delay: f32 = match parts[3].parse() {
            Ok(d) => d,
            Err(_) => {
                eprintln!(
                    "Warning: Skipping invalid delay in scan correct file: {}",
                    parts[3]
                );
                continue;
            }
        };
        let rate: f32 = match parts[4].parse() {
            Ok(r) => r,
            Err(_) => {
                eprintln!(
                    "Warning: Skipping invalid rate in scan correct file: {}",
                    parts[4]
                );
                continue;
            }
        };

        let end_time = start_time + Duration::seconds(duration_sec.round() as i64);
        corrections.push(ScanCorrection {
            start_time,
            end_time,
            delay,
            rate,
        });
    }

    Ok(corrections)
}

fn find_correction_for_time(
    corrections: &[ScanCorrection],
    time: &DateTime<Utc>,
) -> Option<(f32, f32)> {
    for corr in corrections {
        if *time >= corr.start_time && *time < corr.end_time {
            return Some((corr.delay, corr.rate));
        }
    }
    None
}

fn resolve_delay_rate(
    base_delay: f32,
    base_rate: f32,
    corrections: Option<&[ScanCorrection]>,
    time: &DateTime<Utc>,
) -> (f32, f32) {
    if let Some(corrections) = corrections {
        if let Some((delay, rate)) = find_correction_for_time(corrections, time) {
            return (delay, rate);
        }
    }
    (base_delay, base_rate)
}

fn rebin_complex_rows(
    data: &[C32],
    rows: usize,
    original_cols: usize,
    target_cols: usize,
) -> Vec<C32> {
    if rows == 0
        || original_cols == 0
        || target_cols == 0
        || original_cols == target_cols
        || target_cols > original_cols
        || !original_cols.is_multiple_of(target_cols)
    {
        return data.to_vec();
    }

    let group = original_cols / target_cols;
    let mut rebinned = Vec::with_capacity(rows.checked_mul(target_cols).unwrap_or_default());

    for row_idx in 0..rows {
        let row_start = row_idx * original_cols;
        for target_idx in 0..target_cols {
            let mut sum = C32::new(0.0, 0.0);
            for offset in 0..group {
                sum += data[row_start + target_idx * group + offset];
            }
            rebinned.push(sum / group as f32);
        }
    }

    rebinned
}

/// Holds the results of processing a single .cor file, needed for subsequent plotting.
pub struct ProcessResult {
    pub header: CorHeader,
    pub label: Vec<String>,
    pub obs_time: chrono::DateTime<Utc>,
    pub length_arg: i32,
    pub length_sec: f32,
    pub wwz_times_sec: Vec<f32>,
    pub cumulate_len: Vec<f32>,
    pub cumulate_snr: Vec<f32>,
    pub add_plot_times: Vec<DateTime<Utc>>,
    pub add_plot_amp: Vec<f32>,
    pub add_plot_snr: Vec<f32>,
    pub add_plot_phase: Vec<f32>,
    /// Peak baseband frequency [MHz] for each `--frequency --add` window.
    pub add_plot_freq: Vec<f32>,
    pub add_plot_noise: Vec<f32>,
    pub add_plot_res_delay: Vec<f32>,
    pub add_plot_res_rate: Vec<f32>,
    pub(crate) group_delay_fits: Vec<Result<search::GroupDelayEstimate, &'static str>>,
    #[allow(dead_code)]
    pub add_plot_complex: Vec<Complex<f32>>,
}
fn plot_frequency_stat(args: &Args, header: &CorHeader) -> (String, String) {
    if args.rfi.is_empty() {
        (
            "Frequency [MHz]".to_string(),
            format!("{:.3}", header.observing_frequency as f32 / 1e6),
        )
    } else {
        let rfi_str = args
            .rfi
            .iter()
            .map(|s| s.replace(',', "-"))
            .collect::<Vec<String>>()
            .join(", ");
        (
            "Frequency (RFI) [MHz]".to_string(),
            format!(
                "{:.3} ({})",
                header.observing_frequency as f32 / 1e6,
                rfi_str
            ),
        )
    }
}

pub fn process_cor_file(
    input_path: &Path,
    args: &Args,
    time_flag_ranges: &[(DateTime<Utc>, DateTime<Utc>)],
    pp_flag_ranges: &[(u32, u32)],
    suppress_output: bool,
) -> Result<ProcessResult, Box<dyn Error>> {
    args.validate_runtime()?;
    // --- File and Path Setup ---
    let contamination_mode = args.contamination_subtract.is_some();
    let frinz_dir = frinz_output_dir(input_path, args.in_beam);
    fs::create_dir_all(&frinz_dir)?;
    let original_basename = input_path.file_stem().unwrap().to_str().unwrap();
    let basename = if contamination_mode && !original_basename.ends_with("_contamisubt") {
        format!("{}_contamisubt", original_basename)
    } else {
        original_basename.to_string()
    };
    let mut basename_for_output = basename.clone();
    if args.bandpass.is_some() {
        basename_for_output.push_str("_bp");
    }
    if !args.rfi.is_empty() {
        basename_for_output.push_str("_rfi");
    }
    if args.spike34m.is_some() {
        basename_for_output.push_str("_spike34");
    }
    if args.in_beam {
        basename_for_output.push_str("_inbeam");
    }
    let mut label: Vec<String> = basename.split('_').map(String::from).collect();
    if label.len() > 3 {
        let tail = label[3..].join("_");
        label.truncate(3);
        label.push(tail);
    }

    // --- Create Output Directories ---
    let render_plane_plot = args.plot && args.cumulate == 0;
    let plot_dir = if render_plane_plot || args.output_plane || args.fits {
        let dir = if args.in_beam {
            frinz_dir.clone()
        } else {
            let domain = if args.frequency {
                "freq_domain"
            } else {
                "time_domain"
            };
            frinz_dir
                .join("fringe_graph")
                .join(domain)
                .join(format!("len{}s", args.length))
        };
        fs::create_dir_all(&dir)?;
        Some(dir)
    } else {
        None
    };

    let mut output_path: Option<PathBuf> = None;
    if args.output {
        let path = if args.in_beam {
            frinz_dir.clone()
        } else {
            frinz_dir.join("fringe_output")
        };
        fs::create_dir_all(&path)?;
        output_path = Some(path);
    }

    let mut bandpass_output_path: Option<PathBuf> = None;
    if args.bandpass_table {
        let path = if args.in_beam {
            frinz_dir.clone()
        } else {
            frinz_dir.join("bptable")
        };
        fs::create_dir_all(&path)?;
        bandpass_output_path = Some(path);
    }

    if args.cumulate != 0 && !args.in_beam {
        let path = frinz_dir.join(format!("cumulate/len{}s", args.cumulate));
        fs::create_dir_all(&path)?;
    }

    if args.add_plot && !args.in_beam {
        let path = frinz_dir.join("add_plot");
        fs::create_dir_all(&path)?;
    }

    let mut spectrum_output_path: Option<PathBuf> = None;
    if args.spectrum {
        let path = if args.in_beam {
            frinz_dir.clone()
        } else {
            frinz_dir.join("spectrum")
        };
        fs::create_dir_all(&path)?;
        spectrum_output_path = Some(path);
    }

    let mut bandpass_data = args
        .bandpass
        .as_deref()
        .map(read_bandpass_file)
        .transpose()?;
    let mut input_data = if contamination_mode {
        open_input_data_copy_on_write(input_path)?
    } else {
        open_input_data(input_path)?
    };
    let header = parse_header(&mut Cursor::new(input_data.as_slice()))?;
    if let Some(model_path) = &args.contamination_subtract {
        let bytes = input_data
            .as_mut_slice()
            .ok_or("expected copy-on-write input")?;
        crate::contamination::subtract_model(
            bytes,
            &header,
            input_path,
            model_path,
            bandpass_data.as_deref(),
        )?;
    }
    let mut cursor = Cursor::new(input_data.as_slice());
    let declared_pp = header.number_of_sector;
    let available_pp = available_cor_sectors(&header, input_data.as_slice().len())?;
    if available_pp <= 0 {
        return Err("truncated .cor file: no complete visibility sectors are available".into());
    }
    if available_pp < declared_pp {
        eprintln!(
            "#WARN: .cor file is still being written; using {} complete sectors out of {} declared.",
            available_pp, declared_pp
        );
    }
    let original_fft_point = header.fft_point;
    let obsfreq_mhz = (header.observing_frequency / 1_000_000.0).round() as i64;

    let mut effective_fft_point = original_fft_point;
    if let Some(requested_fft_point) = args.fft_rebin {
        if requested_fft_point <= 0 {
            return Err("--fft-rebin には正の値を指定してください".into());
        }
        if requested_fft_point % 2 != 0 {
            return Err("--fft-rebin は偶数である必要があります".into());
        }
        if requested_fft_point > original_fft_point {
            return Err(format!(
                "--fft-rebin ({}) はヘッダーの FFT 点数 ({}) を超えています",
                requested_fft_point, original_fft_point
            )
            .into());
        }

        let original_half = (original_fft_point / 2) as usize;
        let requested_half = (requested_fft_point / 2) as usize;
        if requested_half == 0 || !original_half.is_multiple_of(requested_half) {
            return Err(format!(
                "--fft-rebin ({}) は元のチャンネル数 ({}) を整数分割できません",
                requested_fft_point, original_fft_point
            )
            .into());
        }

        effective_fft_point = requested_fft_point;
    }

    let bw = header.sampling_speed as f32 / 2.0 / 1_000_000.0;
    let rbw = bw / effective_fft_point as f32 * 2.0;

    // --- RFI Handling ---
    let rfi_ranges = parse_rfi_ranges(&args.rfi, rbw)?;
    let has_rfi_npz = args
        .rfi
        .iter()
        .any(|value| value.to_ascii_lowercase().ends_with(".npz"));
    let has_rfi_histogram = has_histogram_mode(&args.rfi);
    let rfi_active = !rfi_ranges.is_empty() || has_rfi_npz || has_rfi_histogram;
    let rfi_display = if has_rfi_histogram {
        "hist".to_string()
    } else if args.rfi.is_empty() {
        "-".to_string()
    } else if rfi_ranges.is_empty() && !has_rfi_npz {
        "(invalid)".to_string()
    } else {
        args.rfi.join(",")
    };
    // RFI ranges are reflected in output tables; no additional banner needed.

    // --- Bandpass Handling ---
    let mut native_bandpass = Vec::new();
    if effective_fft_point != original_fft_point {
        let original_half = (original_fft_point / 2) as usize;
        let target_half = (effective_fft_point / 2) as usize;
        if let Some(bp) = bandpass_data.as_mut() {
            if bp.len() == original_half {
                let rebinned = rebin_complex_rows(bp, 1, original_half, target_half);
                if args.contamination.is_some() {
                    native_bandpass = std::mem::replace(bp, rebinned);
                } else {
                    *bp = rebinned;
                }
            } else if bp.len() == target_half && args.contamination.is_some() {
                let group = original_half / target_half;
                native_bandpass = bp
                    .iter()
                    .flat_map(|&value| std::iter::repeat_n(value, group))
                    .collect();
            } else if bp.len() != target_half {
                eprintln!(
                    "#WARN: バンドパスデータのチャンネル数 ({}) が FFT リビン後のチャンネル数 ({}) と一致しません。補正をスキップします。",
                    bp.len(),
                    target_half
                );
                *bp = Vec::new();
            }
        }
    }

    let bandpass_active = bandpass_data.as_ref().is_some_and(|bp| !bp.is_empty());
    if args.bandpass.is_some() {
        println!(
            "#Bandpass applied: {}",
            if bandpass_active { "True" } else { "False" }
        );
    }

    let norm_acf_context = if args.norm_acf {
        let context = NormAcfContext::load(input_path, &header)?;
        let (left_path, right_path) = context.path_pair();
        println!(
            "#Norm-ACF files: {} | {}",
            left_path.display(),
            right_path.display()
        );
        Some(context)
    } else {
        None
    };

    let mut processing_header = header.clone();
    processing_header.fft_point = effective_fft_point;

    let scan_corrections = if let Some(path) = &args.scan_correct {
        Some(parse_scan_correct_file(path)?)
    } else {
        None
    };

    let spike34m_peaks: Option<Vec<SpikePeak>> = if let Some(spike_path) = &args.spike34m {
        let (auto_header, auto_spectra, _) = read_all_spectra(spike_path)?;
        let spikes = detect_auto_spikes(&auto_header, &auto_spectra);
        if spikes.len() < 2 {
            return Err("--spike34 found fewer than two YAMAGU34 auto-correlation spikes".into());
        }
        Some(spikes)
    } else {
        None
    };

    // --- Output Header Information ---
    if args.output || args.header {
        let header_path = frinz_dir.join("header");
        fs::create_dir_all(&header_path)?;
        let header_info_str = output_header_info(&header, &header_path, &basename_for_output)?;
        if args.header {
            println!("{}", header_info_str);
        }
    }

    // --- Loop and Processing Setup ---
    let (file_start_time, effective_integ_time) = read_sector_metadata(&mut cursor, &header, 0)?;

    let pp = available_pp;
    let mut length = if args.length == 0 { pp } else { args.length };
    if args.length != 0 && args.length > pp {
        length = pp;
    }
    let stfft_plan = stfft::build_plan(args, pp)?;
    let mut loop_count = if let Some(plan) = stfft_plan {
        plan.windows
    } else if (pp - args.skip) / length <= 0 {
        1
    } else if (pp - args.skip) / length <= args.loop_ {
        (pp - args.skip) / length
    } else {
        args.loop_
    };

    if args.cumulate != 0 {
        let available = pp.saturating_sub(args.skip.max(0));
        if args.cumulate > available {
            return Err(format!(
                "the specified cumulation length, {} s, exceeds the observation time, {} s",
                args.cumulate, available
            )
            .into());
        }
        length = args.cumulate;
        loop_count = available.saturating_add(args.cumulate - 1) / args.cumulate;
    }

    let mut delay_tsv = String::new();
    let mut first_delay_header = true;
    let mut freq_tsv = String::new();
    let mut cumulate_len: Vec<f32> = Vec::new();
    let mut cumulate_snr: Vec<f32> = Vec::new();
    let mut wwz_times_sec: Vec<f32> = Vec::new();
    let mut add_plot_amp: Vec<f32> = Vec::new();
    let mut add_plot_phase: Vec<f32> = Vec::new();
    let mut add_plot_freq: Vec<f32> = Vec::new();
    let mut add_plot_snr: Vec<f32> = Vec::new();
    let mut add_plot_noise: Vec<f32> = Vec::new();
    let mut add_plot_times: Vec<DateTime<Utc>> = Vec::new();
    let mut add_plot_res_delay: Vec<f32> = Vec::new();
    let mut add_plot_res_rate: Vec<f32> = Vec::new();
    let mut group_delay_fits = Vec::new();
    let mut add_plot_complex: Vec<Complex<f32>> = Vec::new();

    let primary_search_mode = args.primary_search_mode();
    let fringe_search = primary_search_mode == Some("fringe");
    // Contiguous native channels are averaged around their midpoint. Their
    // fractional offset matters to both the phase intercept and wideband rate.
    let channel_origin_bins = if primary_search_mode == Some("group-delay") {
        0.5 * (1.0 - f64::from(effective_fft_point) / f64::from(original_fft_point))
    } else {
        0.0
    };
    let mut first_output_basename: Option<String> = None;

    for l1 in 0..loop_count {
        let requested_length = if args.cumulate != 0 {
            ((l1 + 1) * length).min(pp.saturating_sub(args.skip.max(0)))
        } else {
            length
        };
        let read_skip = stfft::window_start(args.skip, l1, stfft_plan);
        let read_loop_index = stfft::read_loop_index(l1, stfft_plan);
        let first_sector = || {
            let (first_sector, _) = calculate_sector_range(
                &header,
                requested_length,
                read_skip,
                read_loop_index,
                args.cumulate != 0,
            );
            first_sector as usize
        };
        let (complex_vec, current_obs_time, effective_integ_time) = match read_visibility_data(
            &mut cursor,
            &header,
            requested_length,
            read_skip,
            read_loop_index,
            args.cumulate != 0,
            pp_flag_ranges,
        ) {
            Ok(data) => data,
            Err(_) => break,
        };

        let original_fft_half = (header.fft_point / 2) as usize;
        if original_fft_half == 0 {
            eprintln!("#ERROR: FFT point が不正です (0)。");
            break;
        }

        if complex_vec.len() % original_fft_half != 0 {
            eprintln!(
                "#ERROR: 読み込んだデータ長 ({}) が FFT チャンネル数 ({}) の整数倍ではありません。",
                complex_vec.len(),
                original_fft_half
            );
            break;
        }

        let actual_length = (complex_vec.len() / original_fft_half) as i32;
        if actual_length == 0 {
            eprintln!(
                "#INFO: skip/length の指定により読み取れるセクターが残っていないため、処理を終了します。"
            );
            break;
        }
        let effective_integ_time = if fringe_search {
            fringe_sector_interval(input_data.as_slice(), &header, first_sector())?
                .unwrap_or(effective_integ_time)
        } else {
            effective_integ_time
        };

        let is_flagged = time_flag_ranges
            .iter()
            .any(|(start, end)| current_obs_time >= *start && current_obs_time < *end);

        if is_flagged {
            println!(
                "#INFO: Skipping data at {} due to --flagging time range.",
                current_obs_time.format("%Y-%m-%d %H:%M:%S")
            );
            continue;
        }

        let physical_length = actual_length;
        // Preserve exactly what was read from .cor.  The contamination
        // handoff must describe the frame into which frinZ later subtracts;
        // normalization, rebinning and fringe corrections below are analysis
        // operations and must not alter this copy.
        let raw_contamination_visibility;
        let mut complex_vec = if args.contamination.is_some() {
            raw_contamination_visibility = Some(complex_vec);
            Cow::Borrowed(raw_contamination_visibility.as_deref().unwrap())
        } else {
            raw_contamination_visibility = None;
            Cow::Owned(complex_vec)
        };
        // Every reported fringe value is referenced to the first sample of
        // this --length window.  Its timestamp must therefore be the window
        // start, not the integration midpoint.
        let phase_obs_time = current_obs_time;

        if let Some(norm_ctx) = &norm_acf_context {
            norm_ctx.normalize_cross_visibility(
                complex_vec.to_mut(),
                current_obs_time,
                effective_integ_time,
                requested_length,
                read_skip,
                read_loop_index,
                args.cumulate != 0,
                pp_flag_ranges,
            )?;
        }

        if effective_fft_point != header.fft_point {
            let target_fft_half = (effective_fft_point / 2) as usize;
            complex_vec = Cow::Owned(rebin_complex_rows(
                &complex_vec,
                actual_length as usize,
                original_fft_half,
                target_fft_half,
            ));
        }

        let fft_point_half_used = (effective_fft_point / 2) as usize;
        if complex_vec.len() != actual_length as usize * fft_point_half_used {
            eprintln!(
                "#ERROR: FFT リビン処理後のデータ長 ({}) が期待値 ({}) と一致しません。",
                complex_vec.len(),
                actual_length as usize * fft_point_half_used
            );
            break;
        }

        let (manual_delay_correct, manual_rate_correct) = resolve_delay_rate(
            args.delay_correct,
            args.rate_correct,
            scan_corrections.as_deref(),
            &current_obs_time,
        );
        let manual_acel_correct = args.acel_correct;

        let needs_recorded_times = manual_delay_correct != 0.0
            || manual_rate_correct != 0.0
            || manual_acel_correct != 0.0
            || args.jerk_correct != 0.0
            || args.snap_correct != 0.0
            || (primary_search_mode.is_some() && !fringe_search);
        let recorded_epochs = if args.contamination.is_some() {
            let first = first_sector();
            sector_epochs(
                input_data.as_slice(),
                &header,
                first,
                first + actual_length as usize,
            )?
            .collect::<std::io::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let sector_time_offsets = if needs_recorded_times && !recorded_epochs.is_empty() {
            recorded_epochs
                .iter()
                .map(|&epoch| seconds_between(epoch, file_start_time))
                .collect()
        } else if needs_recorded_times {
            read_sector_time_offsets(
                input_data.as_slice(),
                &header,
                first_sector(),
                actual_length as usize,
            )?
        } else {
            Vec::new()
        };
        if manual_delay_correct != 0.0
            || manual_rate_correct != 0.0
            || manual_acel_correct != 0.0
            || args.jerk_correct != 0.0
            || args.snap_correct != 0.0
        {
            apply_phase_correction_in_place_at_times(
                complex_vec.to_mut(),
                fft_point_half_used,
                manual_rate_correct,
                manual_delay_correct,
                manual_acel_correct,
                args.jerk_correct,
                args.snap_correct,
                header.sampling_speed as u32,
                effective_fft_point as u32,
                &sector_time_offsets,
                processing_header.observing_frequency,
                channel_origin_bins,
            );
        }

        // --spike34 uses the full-band fringe solution as the reference
        // frame. Only after that global correction do we fit the residual
        // phase/rate of every channel and smooth it between the detected
        // YAMAGU34 spikes. Applying each sub-band search result independently
        // would erase the physical full-band phase trend and can reduce SNR.
        let mut spike34_applied_delay = 0.0f32;
        let mut spike34_applied_rate = 0.0f32;
        if let Some(spikes) = &spike34m_peaks {
            let mut fullband_args = args.clone();
            fullband_args.spike34m = None;
            fullband_args.search = vec!["peak".to_string()];
            fullband_args.frequency = false;
            // Force the final FFT evaluation so the global solution has the
            // same phase convention as the user-visible spectrum/search path.
            fullband_args.spectrum = true;
            fullband_args.plot = false;
            fullband_args.raw_visibility = false;
            fullband_args.delay_correct = 0.0;
            fullband_args.rate_correct = 0.0;
            fullband_args.acel_correct = 0.0;
            fullband_args.jerk_correct = 0.0;
            fullband_args.snap_correct = 0.0;
            fullband_args.rate_padding = 1;
            let fullband = search::run_peak_search(
                &complex_vec,
                &processing_header,
                actual_length,
                physical_length,
                effective_integ_time,
                &current_obs_time,
                &file_start_time,
                &rfi_ranges,
                &bandpass_data,
                &fullband_args,
                pp,
                fullband_args.cpu,
                None,
            )?;
            let fullband_delay = fullband.analysis_results.residual_delay;
            let fullband_rate = if physical_length > 1 {
                fullband.analysis_results.residual_rate
            } else {
                0.0
            };
            spike34_applied_delay = fullband_delay;
            spike34_applied_rate = fullband_rate;
            apply_phase_correction_in_place_at_frequency(
                complex_vec.to_mut(),
                fft_point_half_used,
                fullband_rate,
                fullband_delay,
                0.0,
                0.0,
                0.0,
                effective_integ_time,
                header.sampling_speed as u32,
                effective_fft_point as u32,
                0.0,
                processing_header.observing_frequency,
            );
            let spectra: Vec<Vec<C32>> = complex_vec
                .chunks(fft_point_half_used)
                .map(|row| row.to_vec())
                .collect();
            let corrected_spectra = apply_spike_interval_residual_correction(
                &processing_header,
                &spectra,
                effective_integ_time,
                spikes,
            );
            complex_vec = Cow::Owned(corrected_spectra.into_iter().flatten().collect());
        }

        let current_length = actual_length;

        let mut loop_args = args.clone();
        loop_args.channel_origin_bins = channel_origin_bins;
        loop_args.delay_correct = 0.0;
        loop_args.rate_correct = 0.0;
        loop_args.acel_correct = 0.0;
        loop_args.jerk_correct = 0.0;
        loop_args.snap_correct = 0.0;
        loop_args.rate_padding = 1;

        let (
            mut analysis_results,
            mut freq_rate_array,
            mut delay_rate_2d_data_comp,
            _pre_bandpass_results,
        ) = match primary_search_mode {
            Some(mode @ ("peak" | "deep" | "deep2" | "coherent" | "group-delay" | "fringe")) => {
                // Diagnostic plot padding is applied separately, after measuring the fringe.
                let mut search_args = loop_args.clone();
                search_args.plot = false;
                let search = match mode {
                    "deep" => search::run_deep_search_with_phase_times,
                    "coherent" => search::run_coherent_search_with_phase_times,
                    _ => search::run_peak_search_with_phase_times,
                };
                let result = search(
                    &complex_vec,
                    &processing_header,
                    current_length,
                    physical_length,
                    effective_integ_time,
                    &current_obs_time,
                    &file_start_time,
                    &rfi_ranges,
                    &bandpass_data,
                    &search_args,
                    pp,
                    search_args.cpu,
                    None,
                    &sector_time_offsets,
                )?;
                (
                    result.analysis_results,
                    result.freq_rate_array,
                    result.delay_rate_2d_data,
                    result.pre_bandpass_analysis_results,
                )
            }
            _ => {
                // No search or other modes not handled here
                let (
                    mut analysis_results,
                    freq_rate_array,
                    delay_rate_2d_data_comp,
                    pre_bandpass_results,
                ) = run_analysis_pipeline(
                    &complex_vec,
                    &processing_header,
                    &loop_args,
                    None,
                    loop_args.delay_correct,
                    loop_args.rate_correct,
                    loop_args.acel_correct,
                    current_length,
                    physical_length,
                    effective_integ_time,
                    &current_obs_time,
                    &file_start_time,
                    &rfi_ranges,
                    &bandpass_data,
                    false,
                    effective_fft_point,
                )?;
                analysis_results.length_f32 =
                    (physical_length as f32 * effective_integ_time).ceil();
                (
                    analysis_results,
                    freq_rate_array,
                    delay_rate_2d_data_comp,
                    pre_bandpass_results,
                )
            }
        };

        // The data already received the manual correction before entering the
        // analysis/search pipeline. Keep its values for reporting in every mode.
        analysis_results.corrected_delay = manual_delay_correct;
        analysis_results.corrected_rate = manual_rate_correct;

        let mut histogram_result: Option<HistogramRfiResult> = None;
        if has_rfi_histogram {
            let Some(freq_plane) = freq_rate_array.as_mut() else {
                return Err("--rfi histogram requires a frequency-rate plane".into());
            };
            // Use the same fringe-cell convention as `analyze_results`:
            // without search/windows, the reference fringe is exactly
            // (delay=0, rate=0); with delay/rate windows, use the selected
            // in-window result.  A search result has already been corrected
            // into the zero-delay/zero-rate frame, so its current plane is
            // protected at the center as well.
            let (rate_count, delay_count) = delay_rate_2d_data_comp.dim();
            let nearest_rate_index = |target: f32| {
                analysis_results
                    .rate_range
                    .iter()
                    .enumerate()
                    .min_by(|(_, left), (_, right)| {
                        (*left - target)
                            .abs()
                            .partial_cmp(&(*right - target).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(index, _)| index)
                    .unwrap_or(0)
            };
            let nearest_delay_index = |target: f32| {
                analysis_results
                    .delay_range
                    .iter()
                    .enumerate()
                    .min_by(|(_, left), (_, right)| {
                        (*left - target)
                            .abs()
                            .partial_cmp(&(*right - target).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(index, _)| index)
                    .unwrap_or(0)
            };
            let use_selected_window = primary_search_mode.is_none()
                && (!args.drange.is_empty() || !args.rrange.is_empty());
            let target_rate = if use_selected_window {
                analysis_results.residual_rate
            } else {
                0.0
            };
            let target_delay = if use_selected_window {
                analysis_results.residual_delay
            } else {
                0.0
            };
            let protect_peak = (rate_count > 0 && delay_count > 0).then(|| {
                (
                    nearest_rate_index(target_rate).min(rate_count - 1),
                    nearest_delay_index(target_delay).min(delay_count - 1),
                )
            });
            let protected_rate_row = protect_peak.map(|(rate, _)| rate);
            let mut detected = detect_histogram_rfi(
                freq_plane,
                &delay_rate_2d_data_comp,
                protect_peak,
                protected_rate_row,
                loop_args.rayleigh_count,
                loop_args.histogram_bins,
            );
            detected.delay_axis = analysis_results
                .delay_range
                .iter()
                .map(|value| *value as f64)
                .collect();
            detected.rate_axis = analysis_results
                .rate_range
                .iter()
                .map(|value| *value as f64)
                .collect();
            detected.frequency_axis = analysis_results
                .freq_range
                .iter()
                .map(|value| *value as f64)
                .collect();
            // Rebuild delay-rate from the zeroed frequency-rate plane so the
            // reported search result and all plots use the same data. Reapply
            // the delay mask because the transform spreads a sparse mask.
            delay_rate_2d_data_comp = process_ifft(
                freq_plane,
                effective_fft_point,
                delay_rate_2d_data_comp.dim().0,
            );
            detected.zero_delay_rate(&mut delay_rate_2d_data_comp);
            let old_residual_delay = analysis_results.residual_delay;
            let old_residual_rate = analysis_results.residual_rate;
            let old_corrected_delay = analysis_results.corrected_delay;
            let old_corrected_rate = analysis_results.corrected_rate;
            let old_corrected_acel = analysis_results.corrected_acel;
            let old_corrected_jerk = analysis_results.corrected_jerk;
            let old_corrected_snap = analysis_results.corrected_snap;
            let mut refreshed = analyze_results(
                freq_plane,
                &delay_rate_2d_data_comp,
                &processing_header,
                current_length,
                effective_integ_time,
                &current_obs_time,
                delay_rate_2d_data_comp.dim().0,
                &loop_args,
                primary_search_mode,
            );
            refreshed.residual_delay = old_residual_delay;
            refreshed.group_delay = analysis_results.group_delay;
            refreshed.fringe_delay_rate = analysis_results.fringe_delay_rate;
            refreshed.residual_rate = old_residual_rate;
            refreshed.corrected_delay = old_corrected_delay;
            refreshed.corrected_rate = old_corrected_rate;
            refreshed.corrected_acel = old_corrected_acel;
            refreshed.corrected_jerk = old_corrected_jerk;
            refreshed.corrected_snap = old_corrected_snap;
            analysis_results = refreshed;
            histogram_result = Some(detected);
        }

        analysis_results.length_f32 = physical_length as f32 * effective_integ_time;

        // Plot grids may oversample the rate axis by zero-padding the row FFT.
        // Keep this second transform isolated from the native-resolution plane
        // used for all reported measurements and search decisions.
        let plot_products = if render_plane_plot {
            let plot_args = {
                let mut plot_args = loop_args.clone();
                plot_args.rate_padding = args.rate_padding.max(1);
                if primary_search_mode.is_some() {
                    // Search output arrays are already in the final corrected
                    // frame, where the residual peak is at the origin.
                    plot_args.drange.clear();
                    plot_args.rrange.clear();
                    plot_args.mask.clear();
                }
                plot_args
            };
            let (plot_delay_correction, plot_rate_correction) = if primary_search_mode.is_some() {
                analysis_results.fringe_delay_rate.unwrap_or((
                    f64::from(analysis_results.residual_delay),
                    f64::from(analysis_results.residual_rate),
                ))
            } else {
                (0.0, 0.0)
            };
            let (mut plot_freq_rate_array, plot_padding_length) =
                if let Some(Ok(fit)) = analysis_results.group_delay {
                    let mut corrected = complex_vec.to_vec();
                    let epoch = sector_time_offsets[0];
                    let times: Vec<_> = sector_time_offsets
                        .iter()
                        .map(|time| time - epoch)
                        .collect();
                    apply_phase_correction_in_place_at_times(
                        &mut corrected,
                        fft_point_half_used,
                        fit.rate_hz,
                        fit.delay_samples,
                        0.0,
                        0.0,
                        0.0,
                        header.sampling_speed as u32,
                        effective_fft_point as u32,
                        &times,
                        header.observing_frequency,
                        channel_origin_bins,
                    );
                    process_fft(
                        &corrected,
                        physical_length,
                        effective_fft_point,
                        header.sampling_speed,
                        &rfi_ranges,
                        plot_args.rate_padding,
                    )
                } else if plot_delay_correction != 0.0 || plot_rate_correction != 0.0 {
                    process_fft_with_phase_correction_at_frequency(
                        &complex_vec,
                        physical_length,
                        effective_fft_point,
                        processing_header.sampling_speed,
                        &rfi_ranges,
                        plot_args.rate_padding,
                        plot_rate_correction,
                        plot_delay_correction,
                        0.0,
                        0.0,
                        0.0,
                        effective_integ_time,
                        0.0,
                        args.search_reference_frequency(processing_header.observing_frequency),
                    )
                } else {
                    process_fft(
                        &complex_vec,
                        physical_length,
                        effective_fft_point,
                        processing_header.sampling_speed,
                        &rfi_ranges,
                        plot_args.rate_padding,
                    )
                };
            if let Some(mask) = plot_args.rfi_npz_mask.as_deref() {
                let (frequency_count, rate_count) = plot_freq_rate_array.dim();
                if let Some(values) = plot_freq_rate_array.as_slice_mut() {
                    mask.apply_frequency_rate(
                        values,
                        frequency_count,
                        rate_count,
                        processing_header.sampling_speed,
                        effective_fft_point,
                        effective_integ_time,
                    );
                }
            }

            let mut pre_bandpass_freq_rate_array = if render_plane_plot && bandpass_data.is_some() {
                Some(plot_freq_rate_array.clone())
            } else {
                None
            };
            if let Some(bp_data) = &bandpass_data {
                apply_bandpass_correction(&mut plot_freq_rate_array, bp_data);
            }

            // Apply the native-grid histogram decisions to the closest padded
            // rate bin, preserving the same RFI exclusions in the PNG plane.
            if let Some(histogram) = histogram_result.as_ref() {
                let plot_rate_range =
                    crate::utils::rate_cal(plot_padding_length as f32, effective_integ_time);
                let native_rates = &analysis_results.rate_range;
                let native_rate_step = native_rates
                    .get(1)
                    .zip(native_rates.first())
                    .map(|(next, first)| next - first)
                    .unwrap_or(1.0);
                let native_rate_index = |rate: f32| -> usize {
                    if native_rates.len() <= 1 || native_rate_step == 0.0 {
                        0
                    } else {
                        (((rate - native_rates[0]) / native_rate_step).round() as isize)
                            .clamp(0, native_rates.len() as isize - 1)
                            as usize
                    }
                };
                let (frequency_count, padded_rate_count) = plot_freq_rate_array.dim();
                let native_rate_count = histogram.frequency_shape.1;
                if histogram.frequency_shape.0 == frequency_count
                    && native_rate_count > 0
                    && histogram.frequency_mask.len()
                        == histogram.frequency_shape.0 * native_rate_count
                {
                    if let Some(values) = plot_freq_rate_array.as_slice_mut() {
                        if values.len() == frequency_count * padded_rate_count {
                            for frequency in 0..frequency_count {
                                for padded_rate in 0..padded_rate_count {
                                    let rate = plot_rate_range[padded_rate];
                                    let native_rate =
                                        native_rate_index(rate).min(native_rate_count - 1);
                                    if histogram.frequency_mask
                                        [frequency * native_rate_count + native_rate]
                                    {
                                        values[frequency * padded_rate_count + padded_rate] =
                                            C32::new(0.0, 0.0);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let skip_plot_delay_ifft =
                args.frequency && args.drange.is_empty() && !has_histogram_mode(&args.rfi);
            let mut plot_delay_rate = if skip_plot_delay_ifft {
                Array2::zeros((1, 1))
            } else {
                process_ifft(
                    &plot_freq_rate_array,
                    effective_fft_point,
                    plot_padding_length,
                )
            };
            if let Some(mask) = plot_args.rfi_npz_mask.as_deref() {
                let (rate_count, delay_count) = plot_delay_rate.dim();
                if let Some(values) = plot_delay_rate.as_slice_mut() {
                    mask.apply_delay_rate(
                        values,
                        rate_count,
                        delay_count,
                        effective_integ_time,
                        effective_fft_point,
                    );
                }
            }
            if let Some(histogram) = histogram_result.as_ref() {
                let native_rates = &analysis_results.rate_range;
                let native_rate_step = native_rates
                    .get(1)
                    .zip(native_rates.first())
                    .map(|(next, first)| next - first)
                    .unwrap_or(1.0);
                let native_rate_index = |rate: f32| -> usize {
                    if native_rates.len() <= 1 || native_rate_step == 0.0 {
                        0
                    } else {
                        (((rate - native_rates[0]) / native_rate_step).round() as isize)
                            .clamp(0, native_rates.len() as isize - 1)
                            as usize
                    }
                };
                let plot_rates =
                    crate::utils::rate_cal(plot_padding_length as f32, effective_integ_time);
                let (padded_rate_count, delay_count) = plot_delay_rate.dim();
                let (native_rate_count, native_delay_count) = histogram.delay_shape;
                if native_rate_count > 0
                    && histogram.delay_mask.len() == native_rate_count * native_delay_count
                    && delay_count == native_delay_count
                {
                    for padded_rate in 0..padded_rate_count {
                        let native_rate = native_rate_index(plot_rates[padded_rate])
                            .min(native_rate_count.saturating_sub(1));
                        for delay in 0..delay_count {
                            if histogram.delay_mask[native_rate * native_delay_count + delay] {
                                plot_delay_rate[[padded_rate, delay]] = C32::new(0.0, 0.0);
                            }
                        }
                    }
                }
            }

            let plot_analysis_results = analyze_results(
                &plot_freq_rate_array,
                &plot_delay_rate,
                &processing_header,
                current_length,
                effective_integ_time,
                &current_obs_time,
                plot_padding_length,
                &plot_args,
                None,
            );

            let pre_bandpass_analysis_results =
                if let Some(pre_bandpass_freq_rate) = pre_bandpass_freq_rate_array.as_mut() {
                    let mut pre_bandpass_delay_rate = if skip_plot_delay_ifft {
                        Array2::zeros((1, 1))
                    } else {
                        process_ifft(
                            pre_bandpass_freq_rate,
                            effective_fft_point,
                            plot_padding_length,
                        )
                    };
                    if let Some(mask) = plot_args.rfi_npz_mask.as_deref() {
                        let (rate_count, delay_count) = pre_bandpass_delay_rate.dim();
                        if let Some(values) = pre_bandpass_delay_rate.as_slice_mut() {
                            mask.apply_delay_rate(
                                values,
                                rate_count,
                                delay_count,
                                effective_integ_time,
                                effective_fft_point,
                            );
                        }
                    }
                    Some(analyze_results(
                        pre_bandpass_freq_rate,
                        &pre_bandpass_delay_rate,
                        &processing_header,
                        current_length,
                        effective_integ_time,
                        &current_obs_time,
                        plot_padding_length,
                        &plot_args,
                        None,
                    ))
                } else {
                    None
                };

            Some((
                plot_analysis_results,
                plot_freq_rate_array,
                plot_delay_rate,
                pre_bandpass_analysis_results,
            ))
        } else {
            None
        };

        let label_str: Vec<&str> = label.iter().map(|s| s.as_str()).collect();
        let filename_length = if args.length == 0 {
            physical_length
        } else {
            args.length
        };
        let mut base_filename = generate_output_names(
            &processing_header,
            &current_obs_time,
            &label_str,
            rfi_active,
            args.frequency,
            args.bandpass.is_some(),
            filename_length,
        );
        if args.spike34m.is_some() && !base_filename.ends_with("_spike34") {
            base_filename.push_str("_spike34");
        }
        if args.in_beam && !base_filename.ends_with("_inbeam") {
            base_filename.push_str("_inbeam");
        }
        if first_output_basename.is_none() {
            first_output_basename = Some(base_filename.clone());
        }

        if let Some(histogram) = &histogram_result {
            let rfi_dir = frinz_dir.join("rfi");
            let (hist_png, hist_tsv, hist_npz, hist_delay_rate_png) =
                crate::rfi::write_histogram_products(&rfi_dir, &base_filename, histogram)?;
            println!("# RFI histogram PNG written to {:?}", hist_png);
            println!("# RFI histogram TSV written to {:?}", hist_tsv);
            println!("# RFI histogram NPZ written to {:?}", hist_npz);
            println!(
                "# RFI histogram delay-rate marginals PNG written to {:?}",
                hist_delay_rate_png
            );
            println!("# RFI histogram detail PNGs written under {:?}", rfi_dir);
            println!("#RFI histogram: rayleigh-count={}, bins={}, sigma={:.6e}, threshold={:.6e}, frequency-threshold={:.6e}, fit-cells={}, histogram-cells={}, delay-RFI cells={}, celestial cells={}, frequency-RFI cells={}", histogram.rayleigh_count, histogram.histogram_bins, histogram.sigma, histogram.threshold, histogram.frequency_threshold, histogram.valid_count, histogram.hist_valid_count, histogram.candidate_count, histogram.celestial_count, histogram.frequency_mask.iter().filter(|value| **value).count());
        }

        if let Some(raw_visibility) = raw_contamination_visibility.as_deref() {
            let (search_delay_sample, search_rate_hz) = if primary_search_mode.is_some() {
                analysis_results.fitted_delay_rate()?
            } else {
                (0.0, 0.0)
            };
            let correction = ContaminationPhaseCorrectionInput {
                manual_delay_sample: manual_delay_correct,
                manual_rate_hz: manual_rate_correct,
                manual_acel_hz_per_s: manual_acel_correct,
                manual_jerk_hz_per_s2: args.jerk_correct,
                manual_snap_hz_per_s3: args.snap_correct,
                manual_start_time_offset_s: seconds_between(current_obs_time, file_start_time),
                search_delay_sample,
                search_rate_hz,
                search_start_time_offset_s: 0.0,
                target_frame_rotation_deg: 0.0,
            };
            write_contamination_handoff(
                input_path,
                args,
                &header,
                &frinz_dir,
                &base_filename,
                ContaminationWindow {
                    epochs: &recorded_epochs,
                    first_sector: first_sector(),
                    multiple_windows: loop_count > 1,
                    effective_integ_time,
                    raw_visibility,
                    native_bandpass: if native_bandpass.is_empty() {
                        bandpass_data.as_deref().unwrap_or_default()
                    } else {
                        &native_bandpass
                    },
                    bandpass_applied: bandpass_active,
                },
                &analysis_results,
                correction,
            )?;
        }

        if args.spectrum {
            if let Some(path) = &spectrum_output_path {
                let output_stem =
                    insert_product_before_processing_suffixes(&base_filename, "spectrum");
                let output_file_path = path.join(format!("{output_stem}.npz"));
                let legacy_stem =
                    insert_product_before_processing_suffixes(&base_filename, "cross");
                let _ = fs::remove_file(path.join(format!("{legacy_stem}.spec")));
                let npz_path = write_spectrum_npz(
                    &output_file_path,
                    "spectrum",
                    &analysis_results,
                    effective_fft_point as u32,
                    processing_header.number_of_sector as u32,
                )?;
                plot_bandpass_spectrum(
                    &output_file_path,
                    analysis_results
                        .freq_rate_spectrum
                        .as_slice()
                        .ok_or("freq_rate_spectrum が連続メモリではありません")?,
                    effective_fft_point,
                    1,
                )?;
                println!("Spectrum NPZ written to {:?}", npz_path);
            }
        }

        if args.bandpass_table {
            if let Some(path) = &bandpass_output_path {
                let output_stem =
                    insert_product_before_processing_suffixes(&base_filename, "bptable");
                let output_file_path = path.join(format!("{output_stem}.npz"));
                let _ = fs::remove_file(path.join(format!("{output_stem}.bin")));
                let npz_path = write_spectrum_npz(
                    &output_file_path,
                    "bptable",
                    &analysis_results,
                    effective_fft_point as u32,
                    processing_header.number_of_sector as u32,
                )?;
                plot_bandpass_spectrum(
                    &output_file_path,
                    analysis_results
                        .freq_rate_spectrum
                        .as_slice()
                        .ok_or("freq_rate_spectrum が連続メモリではありません")?,
                    effective_fft_point,
                    0,
                )?;
                println!("Bandpass NPZ written to {:?}", npz_path);
            }
        }

        if args.dynamic_spectrum {
            let dynamic_spectrum_dir = if args.in_beam {
                frinz_dir.clone()
            } else {
                frinz_dir.join("dynamic_spectrum")
            };
            fs::create_dir_all(&dynamic_spectrum_dir)?;
            let label_str: Vec<&str> = label.iter().map(|s| s.as_str()).collect();
            let mut base_filename = generate_output_names(
                &processing_header,
                &current_obs_time,
                &label_str,
                rfi_active,
                args.frequency,
                args.bandpass.is_some(),
                filename_length,
            );
            if args.spike34m.is_some() && !base_filename.ends_with("_spike34") {
                base_filename.push_str("_spike34");
            }
            if args.in_beam && !base_filename.ends_with("_inbeam") {
                base_filename.push_str("_inbeam");
            }
            let fft_point_half = (effective_fft_point / 2) as usize;
            let available_rows = complex_vec.len() / fft_point_half;
            let requested_rows = physical_length.max(0) as usize;
            let usable_rows = requested_rows.min(available_rows);
            let usable_len = usable_rows * fft_point_half;
            let spectrum_array =
                ArrayView2::from_shape((usable_rows, fft_point_half), &complex_vec[..usable_len])?;
            let frequency_stem = insert_product_before_processing_suffixes(
                &base_filename,
                "dynamic_spectrum_frequency",
            );
            let output_path_freq = dynamic_spectrum_dir.join(format!("{frequency_stem}.png"));
            plot_dynamic_spectrum_freq(
                output_path_freq.to_str().unwrap(),
                &spectrum_array,
                &processing_header,
                &current_obs_time,
                current_length,
                effective_integ_time,
            )?;
            let time_axis: Vec<f64> = (0..usable_rows)
                .map(|row| row as f64 * effective_integ_time as f64)
                .collect();
            let channel_width_mhz =
                processing_header.sampling_speed as f64 / effective_fft_point as f64 / 1.0e6;
            let frequency_axis: Vec<f64> = (0..fft_point_half)
                .map(|channel| {
                    processing_header.observing_frequency / 1.0e6
                        + channel as f64 * channel_width_mhz
                })
                .collect();
            let dynamic_npz = if args.npz {
                let mut npz = NamedNpz::new(NpyMeta::new(
                    "dynamic_spectrum",
                    effective_fft_point as u32,
                    processing_header.number_of_sector as u32,
                ));
                npz.add_f64_1d("time_s", &time_axis);
                npz.add_f64_1d("frequency_mhz", &frequency_axis);
                npz.add_complex64_2d(
                    "spectrum",
                    spectrum_array.dim(),
                    spectrum_array.iter().copied(),
                )?;
                Some(npz)
            } else {
                None
            };
            let mut lag_data = Array::zeros((usable_rows, effective_fft_point as usize));
            let fft_point_usize = effective_fft_point as usize;
            let ifft = cached_fft_plan(fft_point_usize, true);
            let mut ifft_work = vec![C32::new(0.0, 0.0); fft_point_usize];
            let mut ifft_scratch = vec![C32::new(0.0, 0.0); ifft.get_inplace_scratch_len()];
            for (i, row) in spectrum_array.rows().into_iter().enumerate() {
                ifft_work.fill(C32::new(0.0, 0.0));
                ifft_work[..row.len()].copy_from_slice(row.as_slice().unwrap());
                ifft.process_with_scratch(&mut ifft_work, &mut ifft_scratch);

                let half = fft_point_usize / 2;
                let mut lag_row = lag_data.row_mut(i);
                for (j, value) in lag_row.iter_mut().enumerate() {
                    let source_index = if j < half {
                        half - 1 - j
                    } else {
                        fft_point_usize - 1 - (j - half)
                    };
                    *value = ifft_work[source_index].norm() / fft_point_usize as f32;
                }
            }
            let lag_stem = insert_product_before_processing_suffixes(
                &base_filename,
                "dynamic_spectrum_time_lag",
            );
            let output_path_lag = dynamic_spectrum_dir.join(format!("{lag_stem}.png"));
            plot_dynamic_spectrum_lag(
                output_path_lag.to_str().unwrap(),
                &lag_data,
                &processing_header,
                &current_obs_time,
                current_length,
                effective_integ_time,
            )?;
            let delay_axis: Vec<f64> = (0..fft_point_usize)
                .map(|index| -(fft_point_usize as f64 / 2.0) + 1.0 + index as f64)
                .collect();
            if let Some(mut npz) = dynamic_npz {
                npz.add_f64_1d("delay_sample", &delay_axis);
                npz.add_f32_2d("lag_amplitude", lag_data.dim(), lag_data.iter().copied())?;
                npz.write(&output_path_freq.with_extension("npz"))?;
                let _ = fs::remove_file(output_path_lag.with_extension("npz"));
            }
        }

        // The time-domain samples are no longer needed by plots or exporters.
        drop(complex_vec);

        // Search runs on data after the manual delay/rate correction, so the
        // Res-Delay and Res-Rate columns must report only the newly estimated
        // residual. Keep the original values for plots, which show residual
        // and applied correction in separate fields.
        let mut output_analysis_results = analysis_results.clone();
        if primary_search_mode.is_some() {
            output_analysis_results.corrected_delay = 0.0;
            output_analysis_results.corrected_rate = 0.0;
        }

        if !args.frequency {
            let mut delay_output_line = format!(
                "{} {:>6}",
                format_delay_output(
                    &output_analysis_results,
                    &label_str,
                    args.length,
                    &rfi_display,
                    bandpass_active,
                    norm_acf_context.is_some(),
                ),
                obsfreq_mhz,
            );
            let group_delay = output_analysis_results.group_delay.as_ref();
            if let Some(fit) = group_delay {
                group_delay_fits.push(*fit);
                delay_output_line.push('\t');
                delay_output_line.push_str(&group_delay_fields(fit));
            }
            if first_delay_header {
                let station1_label = format!("{}-azel", header.station1_name.trim());
                let station2_label = format!("{}-azel", header.station2_name.trim());
                let mut columns = format!(
                    "# {:<17}   {:<5}  {:<10} {:<8} {:>14} {:>7} {:>10}  {:>10}  {:>15}   {:>15}   {:^26} {:^26} {:>12}   {:<15} {:<5} {:<5} {:>6}",
                    "Epoch",
                    "Label",
                    "Source",
                    "Length",
                    "Amp",
                    "SNR",
                    "Phase",
                    "Noise-level",
                    "Res-Delay",
                    "Res-Rate",
                    station1_label,
                    station2_label,
                    "MJD",
                    "RFI",
                    "BP",
                    "ACF",
                    "obsfreq",
                );
                let mut units = format!(
                    "# {:<17}   {:<5}  {:<10} {:>8} {:>14} {:>7} {:>10}  {:>10}  {:>15}   {:>15}   {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>12}   {:<15} {:<5} {:<5} {:>6}",
                    "",
                    "",
                    "",
                    "[s]",
                    "[%]",
                    "",
                    "[deg]",
                    "1-sigma[%]",
                    "[sample]",
                    "[Hz]",
                    "az[deg]",
                    "el[deg]",
                    "hgt[m]",
                    "az[deg]",
                    "el[deg]",
                    "hgt[m]",
                    "",
                    "",
                    "[T/F]",
                    "[T/F]",
                    "[MHz]",
                );
                if group_delay.is_some() {
                    columns.push_str(&format!("\t{}", GROUP_DELAY_COLUMNS.join("\t")));
                    units.push_str(&format!("\t{}", GROUP_DELAY_UNITS.join("\t")));
                }
                let border = format!("#{}", "*".repeat(columns.len().saturating_sub(1)));
                let header_str = format!("{border}\n{columns}\n{units}\n{border}");
                if !suppress_output {
                    println!("{}", header_str);
                }
                if args.output {
                    let format_header = if group_delay.is_some() {
                        format_group_delay_tsv_header
                    } else {
                        format_delay_tsv_header
                    };
                    delay_tsv
                        .push_str(&format_header(&header.station1_name, &header.station2_name));
                }
                first_delay_header = false;
            }
            if !suppress_output {
                println!("{}", delay_output_line);
            }
            if args.output {
                delay_tsv.push_str(&format_delay_tsv_row(
                    &output_analysis_results,
                    &label_str,
                    &rfi_display,
                    bandpass_active,
                    norm_acf_context.is_some(),
                    obsfreq_mhz,
                ));
                delay_tsv.push('\n');
            }

            if args.cumulate != 0 {
                // Use actual (unpadded) integration time for cumulation plot
                let integ_time = physical_length as f32 * effective_integ_time;
                cumulate_len.push(integ_time);
                cumulate_snr.push(analysis_results.delay_snr);
            }

            add_plot_amp.push(analysis_results.delay_max_amp * 100.0);
            add_plot_phase.push(analysis_results.delay_phase);
            add_plot_times.push(phase_obs_time);
            wwz_times_sec.push(
                phase_obs_time
                    .signed_duration_since(file_start_time)
                    .num_milliseconds() as f32
                    / 1000.0,
            );
            let phase_rad = analysis_results.delay_phase.to_radians();
            let complex_sample = Complex::from_polar(analysis_results.delay_max_amp, phase_rad);
            add_plot_complex.push(complex_sample);

            if args.add_plot || args.stfft > 0 || args.cumulate != 0 {
                add_plot_snr.push(analysis_results.delay_snr);
                add_plot_noise.push(analysis_results.delay_noise * 100.0);
                add_plot_res_delay.push(analysis_results.residual_delay);
                add_plot_res_rate.push(analysis_results.residual_rate);
            }
        } else {
            let freq_output_line = format!(
                "{} {:>6}",
                format_freq_output(
                    &output_analysis_results,
                    &label_str,
                    args.length,
                    &rfi_display,
                    bandpass_active,
                    norm_acf_context.is_some(),
                ),
                obsfreq_mhz,
            );
            if l1 == 0 {
                let station1_label = format!("{}-azel", header.station1_name.trim());
                let station2_label = format!("{}-azel", header.station2_name.trim());
                let columns = format!(
                    "# {:<17}   {:<5}  {:<10} {:<8} {:>14}  {:>7}   {:>10} {:>12} {:>10} {:>15} {:^23}  {:^23} {:>12}   {:<15} {:<5} {:<5} {:>6}",
                    "Epoch",
                    "Label",
                    "Source",
                    "Length",
                    "Amp",
                    "SNR",
                    "Phase",
                    "Frequency",
                    "Noise-level",
                    "Res-Rate",
                    station1_label,
                    station2_label,
                    "MJD",
                    "RFI",
                    "BP",
                    "ACF",
                    "obsfreq",
                );
                let units = format!(
                    "# {:<17}   {:<5}  {:<10} {:>8} {:>14}  {:>7}   {:>10} {:>12} {:>10} {:>15} {:>7} {:>7} {:>7}  {:>7} {:>7} {:>7} {:>12}   {:<15} {:<5} {:<5} {:>6}",
                    "",
                    "",
                    "",
                    "[s]",
                    "[%]",
                    "",
                    "[deg]",
                    "[MHz]",
                    "1-sigma[%]",
                    "[Hz]",
                    "az[deg]",
                    "el[deg]",
                    "hgt[m]",
                    "az[deg]",
                    "el[deg]",
                    "hgt[m]",
                    "",
                    "",
                    "[T/F]",
                    "[T/F]",
                    "[MHz]",
                );
                let border = format!("#{}", "*".repeat(columns.len().saturating_sub(1)));
                let header_str = format!("{border}\n{columns}\n{units}\n{border}");
                if !suppress_output {
                    println!("{}", header_str);
                }
                if args.output {
                    freq_tsv.push_str(&format_freq_tsv_header(
                        &header.station1_name,
                        &header.station2_name,
                    ));
                }
            }
            if !suppress_output {
                println!("{}", freq_output_line);
            }
            if args.output {
                freq_tsv.push_str(&format_freq_tsv_row(
                    &output_analysis_results,
                    &label_str,
                    &rfi_display,
                    bandpass_active,
                    norm_acf_context.is_some(),
                    obsfreq_mhz,
                ));
                freq_tsv.push('\n');
            }

            if l1 == loop_count - 1 && args.output {
                if let Some(path) = &output_path {
                    let length_label = if args.length == 0 {
                        "0".to_string()
                    } else {
                        args.length.to_string()
                    };
                    let out_dir = if args.in_beam {
                        path.clone()
                    } else {
                        path.join(format!("freq_domain/len{}s", length_label))
                    };
                    fs::create_dir_all(&out_dir)?;
                    let output_basename = first_output_basename.as_ref().unwrap_or(&base_filename);
                    let output_stem = insert_product_before_processing_suffixes(
                        output_basename,
                        "freq_rate_search",
                    );
                    let output_file_path = out_dir.join(format!("{output_stem}.tsv"));
                    fs::write(output_file_path, &freq_tsv)?;
                }
            }

            if args.cumulate != 0 {
                let integ_time = physical_length as f32 * effective_integ_time;
                cumulate_len.push(integ_time);
                cumulate_snr.push(analysis_results.freq_snr);
            }

            if args.add_plot || args.stfft > 0 || args.cumulate != 0 {
                add_plot_times.push(phase_obs_time);
                add_plot_amp.push(analysis_results.freq_max_amp * 100.0);
                add_plot_snr.push(analysis_results.freq_snr);
                add_plot_phase.push(analysis_results.freq_phase);
                add_plot_freq.push(analysis_results.freq_freq);
                add_plot_noise.push(analysis_results.freq_noise * 100.0);
                add_plot_res_delay.push(analysis_results.residual_delay);
                add_plot_res_rate.push(analysis_results.residual_rate);
            }
        }

        if args.fits && args.cumulate == 0 {
            if let Some(plot_dir) = &plot_dir {
                let product = if args.frequency {
                    "freq_rate_search"
                } else {
                    "delay_rate_search"
                };
                let output_stem =
                    insert_product_before_processing_suffixes(&base_filename, product);
                let output_filename = plot_dir.join(format!("{output_stem}.fits"));
                let date_obs = current_obs_time.to_rfc3339();
                let metadata = FitsMetadata {
                    source_name: &analysis_results.source_name,
                    date_obs: &date_obs,
                    observing_frequency_hz: processing_header.observing_frequency,
                };

                if args.frequency {
                    let frequency_axis = analysis_results
                        .freq_range
                        .as_slice()
                        .ok_or("frequency axis is not contiguous")?;
                    let rate_axis = analysis_results.rate_range.as_slice();
                    let freq_rate = freq_rate_array.as_ref().ok_or(
                        "--frequency が指定されているのに freq_rate_array が保持されていません",
                    )?;
                    let frequency_count = freq_rate.shape()[0];
                    let rate_count = freq_rate.shape()[1];
                    let pixels = (0..rate_count).flat_map(|rate_idx| {
                        (0..frequency_count)
                            .map(move |frequency_idx| freq_rate[[frequency_idx, rate_idx]].norm())
                    });
                    write_fits_image(
                        &output_filename,
                        FitsAxis {
                            name: "FREQ",
                            unit: "MHz",
                            values: frequency_axis,
                        },
                        FitsAxis {
                            name: "RATE",
                            unit: "Hz",
                            values: rate_axis,
                        },
                        metadata,
                        pixels,
                    )?;
                } else {
                    let delay_axis = analysis_results
                        .delay_range
                        .as_slice()
                        .ok_or("delay axis is not contiguous")?;
                    let rate_axis = analysis_results.rate_range.as_slice();
                    let pixels = delay_rate_2d_data_comp.iter().map(|value| value.norm());
                    write_fits_image(
                        &output_filename,
                        FitsAxis {
                            name: "DELAY",
                            unit: "sample",
                            values: delay_axis,
                        },
                        FitsAxis {
                            name: "RATE",
                            unit: "Hz",
                            values: rate_axis,
                        },
                        metadata,
                        pixels,
                    )?;
                }
                println!("FITS plane written to {:?}", output_filename);
            }
        }

        if args.output_plane {
            let (product, values, coordinates, axis) = if args.frequency {
                (
                    "freq_rate_plane",
                    freq_rate_array
                        .as_ref()
                        .ok_or("frequency-rate plane is missing")?
                        .t(),
                    analysis_results
                        .freq_range
                        .as_slice()
                        .ok_or("frequency axis is not contiguous")?,
                    PlaneAxis::Frequency {
                        observing_hz: processing_header.observing_frequency,
                    },
                )
            } else {
                (
                    "delay_rate_plane",
                    delay_rate_2d_data_comp.view(),
                    analysis_results
                        .delay_range
                        .as_slice()
                        .ok_or("delay axis is not contiguous")?,
                    PlaneAxis::Delay,
                )
            };
            let product = if loop_count > 1 {
                format!("{product}_pp{}_n{physical_length}", first_sector())
            } else {
                product.to_owned()
            };
            let stem = insert_product_before_processing_suffixes(&base_filename, &product);
            let path = plot_dir
                .as_ref()
                .expect("output plane directory exists")
                .join(format!("{stem}.tsv"));
            let delay_bounds = if args.frequency {
                None
            } else {
                window_bounds(&args.drange)
            };
            write_complex_plane_tsv(
                &path,
                values,
                &analysis_results.rate_range,
                coordinates,
                axis,
                window_bounds(&args.rrange),
                delay_bounds,
            )?;
            println!("# Complex plane TSV written to {:?}", path);
        }

        if render_plane_plot {
            if let Some(plot_dir) = &plot_dir {
                let (
                    plot_analysis_results,
                    plot_freq_rate_array,
                    plot_delay_rate_2d_data_comp,
                    plot_pre_bandpass_results,
                ) = plot_products
                    .as_ref()
                    .expect("plot products are built when --plot is enabled");
                let product = if args.frequency {
                    "freq_rate_search"
                } else {
                    "delay_rate_search"
                };
                let output_stem =
                    insert_product_before_processing_suffixes(&base_filename, product);
                let output_filename = plot_dir.join(format!("{output_stem}.png"));

                if args.npz && !args.frequency {
                    let rate_axis: Vec<f64> = plot_analysis_results
                        .rate_range
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let delay_axis: Vec<f64> = plot_analysis_results
                        .delay_range
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let npz_path = npz_sidecar_path(&output_filename, "plot_delay_rate");
                    let mut npz = NamedNpz::new(NpyMeta::new(
                        "plot_delay_rate",
                        effective_fft_point as u32,
                        processing_header.number_of_sector as u32,
                    ));
                    npz.add_f64_1d("rate_hz", &rate_axis);
                    npz.add_f64_1d("delay_sample", &delay_axis);
                    npz.add_complex64_2d(
                        "delay_rate",
                        plot_delay_rate_2d_data_comp.dim(),
                        plot_delay_rate_2d_data_comp.iter().copied(),
                    )?;
                    npz.write(&npz_path)?;
                } else if args.npz {
                    let freq_rate = plot_freq_rate_array;
                    let frequency_axis: Vec<f64> = plot_analysis_results
                        .freq_range
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let rate_axis: Vec<f64> = plot_analysis_results
                        .rate_range
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let npz_path = npz_sidecar_path(&output_filename, "plot_freq_rate");
                    let mut npz = NamedNpz::new(NpyMeta::new(
                        "plot_freq_rate",
                        effective_fft_point as u32,
                        processing_header.number_of_sector as u32,
                    ));
                    npz.add_f64_1d("frequency_mhz", &frequency_axis);
                    npz.add_f64_1d("rate_hz", &rate_axis);
                    npz.add_complex64_2d("freq_rate", freq_rate.dim(), freq_rate.iter().copied())?;
                    npz.write(&npz_path)?;
                }

                if !args.frequency {
                    let mask_bounds = delay_rate_mask_bounds(&args.mask);
                    let delay_profile: Vec<(f64, f64)> = plot_analysis_results
                        .delay_range
                        .iter()
                        .zip(plot_analysis_results.visibility.iter())
                        .map(|(&x, &y)| (x as f64, y as f64))
                        .collect();
                    let rate_profile: Vec<(f64, f64)> = plot_analysis_results
                        .rate_range
                        .iter()
                        .zip(plot_analysis_results.delay_rate.iter())
                        .map(|(&x, &y)| (x as f64, y as f64))
                        .collect();
                    let delay_profile_pre_bp: Option<Vec<(f64, f64)>> =
                        plot_pre_bandpass_results.as_ref().map(|pre| {
                            pre.delay_range
                                .iter()
                                .zip(pre.visibility.iter())
                                .map(|(&x, &y)| (x as f64, y as f64))
                                .collect()
                        });
                    let rate_profile_pre_bp: Option<Vec<(f64, f64)>> =
                        plot_pre_bandpass_results.as_ref().map(|pre| {
                            pre.rate_range
                                .iter()
                                .zip(pre.delay_rate.iter())
                                .map(|(&x, &y)| (x as f64, y as f64))
                                .collect()
                        });
                    let rows = plot_delay_rate_2d_data_comp.shape()[0] as u32;
                    let cols = plot_delay_rate_2d_data_comp.shape()[1] as u32;
                    let delay_data: Vec<f32> =
                        plot_analysis_results.delay_range.iter().copied().collect();
                    let rate_data: Vec<f32> = plot_analysis_results.rate_range.to_vec();
                    let mut plot_drange: Vec<f32> = if args.drange.len() == 2
                        && matches!(
                            primary_search_mode,
                            Some("peak") | Some("deep") | Some("deep2")
                        ) {
                        vec![
                            args.drange[0] - analysis_results.corrected_delay,
                            args.drange[1] - analysis_results.corrected_delay,
                        ]
                    } else {
                        args.drange.clone()
                    };
                    let mut plot_rrange: Vec<f32> = if args.rrange.len() == 2
                        && matches!(
                            primary_search_mode,
                            Some("peak") | Some("deep") | Some("deep2")
                        ) {
                        vec![
                            args.rrange[0] - analysis_results.corrected_rate,
                            args.rrange[1] - analysis_results.corrected_rate,
                        ]
                    } else {
                        args.rrange.clone()
                    };

                    // In in-beam mode, default to full delay-rate plane coverage when no window is specified.
                    if args.in_beam && plot_drange.len() != 2 {
                        if let (Some(&d0), Some(&d1)) = (delay_data.first(), delay_data.last()) {
                            plot_drange = vec![d0, d1];
                        }
                    }
                    if args.in_beam && plot_rrange.len() != 2 {
                        if let (Some(&r0), Some(&r1)) = (rate_data.first(), rate_data.last()) {
                            plot_rrange = vec![r0, r1];
                        }
                    }
                    let (delay_plot_min, delay_plot_max) = if plot_drange.len() == 2 {
                        (
                            plot_drange[0].min(plot_drange[1]) as f64,
                            plot_drange[0].max(plot_drange[1]) as f64,
                        )
                    } else {
                        (-10.0_f64, 10.0_f64)
                    };
                    let (rate_plot_min, rate_plot_max) = if plot_rrange.len() == 2 {
                        (
                            plot_rrange[0].min(plot_rrange[1]) as f64,
                            plot_rrange[0].max(plot_rrange[1]) as f64,
                        )
                    } else {
                        let rate_low =
                            if (-8.0 / analysis_results.length_f32 as f64) < rate_data[0] as f64 {
                                rate_data[0] as f64 * effective_integ_time as f64
                            } else {
                                -4.0 / (analysis_results.length_f32 as f64
                                    * effective_integ_time as f64)
                            };
                        let rate_high = if (8.0 / analysis_results.length_f32 as f64)
                            > *rate_data.last().unwrap_or(&rate_data[0]) as f64
                        {
                            *rate_data.last().unwrap_or(&rate_data[0]) as f64
                                * effective_integ_time as f64
                        } else {
                            4.0 / (analysis_results.length_f32 as f64 * effective_integ_time as f64)
                        };
                        (rate_low, rate_high)
                    };

                    let delay_indices: Vec<usize> = delay_data
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &d)| {
                            let d = d as f64;
                            if d >= delay_plot_min && d <= delay_plot_max {
                                Some(idx)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let rate_indices: Vec<usize> = rate_data
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &r)| {
                            let r = r as f64;
                            if r >= rate_plot_min && r <= rate_plot_max {
                                Some(idx)
                            } else {
                                None
                            }
                        })
                        .collect();

                    let x_start = delay_indices.first().copied().unwrap_or(0);
                    let x_end = delay_indices
                        .last()
                        .copied()
                        .unwrap_or_else(|| cols.saturating_sub(1) as usize);
                    let y_start = rate_indices.first().copied().unwrap_or(0);
                    let y_end = rate_indices
                        .last()
                        .copied()
                        .unwrap_or_else(|| rows.saturating_sub(1) as usize);
                    let mut max_norm = 0.0f32;
                    for r_idx in y_start..=y_end.min(rows.saturating_sub(1) as usize) {
                        for d_idx in x_start..=x_end.min(cols.saturating_sub(1) as usize) {
                            let delay = delay_data[d_idx];
                            let rate = rate_data[r_idx];
                            if in_delay_rate_mask(delay, rate, mask_bounds) {
                                continue;
                            }
                            max_norm =
                                max_norm.max(plot_delay_rate_2d_data_comp[[r_idx, d_idx]].norm());
                        }
                    }

                    let (heatmap_res_x, heatmap_res_y) = if args.in_beam {
                        // In in-beam mode, draw with 3x the native array dimensions.
                        (
                            (cols as usize).saturating_mul(3).max(3),
                            (rows as usize).saturating_mul(3).max(3),
                        )
                    } else {
                        // In normal time-domain plot mode, use a fixed rendering resolution.
                        (1500, 1500)
                    };

                    let x_span = (x_end.saturating_sub(x_start)).max(1) as f64;
                    let y_span = (y_end.saturating_sub(y_start)).max(1) as f64;
                    let heatmap_func = move |delay: f64, rate: f64| -> f64 {
                        if in_delay_rate_mask(delay as f32, rate as f32, mask_bounds) {
                            return 0.0;
                        }
                        let d_min = delay_plot_min;
                        let d_max = delay_plot_max;
                        let r_min = rate_plot_min;
                        let r_max = rate_plot_max;
                        let d_den = (d_max - d_min).abs().max(1e-12);
                        let r_den = (r_max - r_min).abs().max(1e-12);
                        let x_img = ((delay - d_min) / d_den * x_span).max(0.0).min(x_span);
                        let y_img = ((rate - r_min) / r_den * y_span).max(0.0).min(y_span);
                        let x_floor = x_img.floor() as usize;
                        let y_floor = y_img.floor() as usize;
                        let x_ceil = (x_img.ceil() as usize).min(x_span as usize);
                        let y_ceil = (y_img.ceil() as usize).min(y_span as usize);
                        let fx = x_img - x_img.floor();
                        let fy = y_img - y_img.floor();
                        let gx_floor = x_start + x_floor;
                        let gy_floor = y_start + y_floor;
                        let gx_ceil = (x_start + x_ceil).min(x_end);
                        let gy_ceil = (y_start + y_ceil).min(y_end);
                        let q11 = plot_delay_rate_2d_data_comp[[gy_floor, gx_floor]].norm() as f64;
                        let q12 = plot_delay_rate_2d_data_comp[[gy_floor, gx_ceil]].norm() as f64;
                        let q21 = plot_delay_rate_2d_data_comp[[gy_ceil, gx_floor]].norm() as f64;
                        let q22 = plot_delay_rate_2d_data_comp[[gy_ceil, gx_ceil]].norm() as f64;
                        let r1 = q11 * (1.0 - fx) + q12 * fx;
                        let r2 = q21 * (1.0 - fx) + q22 * fx;
                        r1 * (1.0 - fy) + r2 * fy
                    };

                    let (length_key, length_val) = if !pp_flag_ranges.is_empty() {
                        let flag_str = pp_flag_ranges
                            .iter()
                            .map(|(s, e)| format!("{}-{}", s, e))
                            .collect::<Vec<String>>()
                            .join(", ");
                        (
                            "Length (flag) [s]".to_string(),
                            format!("{:.3} ({})", analysis_results.length_f32.ceil(), flag_str),
                        )
                    } else {
                        (
                            "Length [s]".to_string(),
                            format!("{:.3}", analysis_results.length_f32.ceil()),
                        )
                    };
                    let (freq_key, freq_val) = plot_frequency_stat(args, &header);

                    let stat_keys = vec![
                        "Epoch (UTC)",
                        "Station 1 & 2",
                        "Source",
                        &length_key,
                        &freq_key,
                        "Peak Amp [%]",
                        "Peak Phs [deg]",
                        "SNR (1 σ [%])",
                        "Delay (residual) [sps]",
                        "Delay (corrected) [sps]",
                        "Rate (residual) [mHz]",
                        "Rate (corrected) [mHz]",
                    ];
                    let stat_vals = vec![
                        analysis_results.yyyydddhhmmss1.to_string(),
                        format!("{} & {}", header.station1_name, header.station2_name),
                        analysis_results.source_name.to_string(),
                        length_val,
                        freq_val,
                        format!("{:.8e}", analysis_results.delay_max_amp * 100.0),
                        format!("{:+.5}", analysis_results.delay_phase),
                        format!(
                            "{:.3} ({:.6})",
                            analysis_results.delay_snr,
                            analysis_results.delay_noise * 100.0
                        ),
                        format!("{:+.6}", analysis_results.residual_delay),
                        format!("{:+.6}", analysis_results.corrected_delay),
                        format!("{:+.6}", analysis_results.residual_rate * 1000.0),
                        format!("{:+.6}", analysis_results.corrected_rate * 1000.0),
                    ];
                    delay_plane(
                        &delay_profile,
                        delay_profile_pre_bp.as_deref(),
                        &rate_profile,
                        rate_profile_pre_bp.as_deref(),
                        heatmap_func,
                        &stat_keys.iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
                        &stat_vals.iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
                        output_filename.to_str().unwrap(),
                        &plot_analysis_results.rate_range,
                        analysis_results.length_f32,
                        effective_integ_time,
                        &plot_drange,
                        &plot_rrange,
                        mask_bounds,
                        max_norm as f64,
                        heatmap_res_x,
                        heatmap_res_y,
                        args.in_beam,
                    )?;
                } else {
                    let freq_rate_array = plot_freq_rate_array;
                    let freq_amp_profile: Vec<(f64, f64)> = plot_analysis_results
                        .freq_range
                        .iter()
                        .zip(
                            plot_analysis_results
                                .freq_rate_spectrum
                                .iter()
                                .map(|c| c.norm()),
                        )
                        .map(|(&x, y)| (x as f64, y as f64))
                        .collect();
                    let freq_phase_profile: Vec<(f64, f64)> = plot_analysis_results
                        .freq_range
                        .iter()
                        .zip(
                            plot_analysis_results
                                .freq_rate_spectrum
                                .iter()
                                .map(|c| safe_arg(c).to_degrees()),
                        )
                        .map(|(&x, y)| (x as f64, y as f64))
                        .collect();
                    let freq_phase_profile_pre_bp: Option<Vec<(f64, f64)>> =
                        plot_pre_bandpass_results.as_ref().map(|pre| {
                            pre.freq_range
                                .iter()
                                .zip(
                                    pre.freq_rate_spectrum
                                        .iter()
                                        .map(|c| safe_arg(c).to_degrees()),
                                )
                                .map(|(&x, y)| (x as f64, y as f64))
                                .collect()
                        });
                    let rate_profile: Vec<(f64, f64)> = plot_analysis_results
                        .rate_range
                        .iter()
                        .zip(plot_analysis_results.freq_rate.iter())
                        .map(|(&x, &y)| (x as f64, y as f64))
                        .collect();
                    let freq_amp_profile_pre_bp: Option<Vec<(f64, f64)>> =
                        plot_pre_bandpass_results.as_ref().map(|pre| {
                            pre.freq_range
                                .iter()
                                .zip(pre.freq_rate_spectrum.iter().map(|c| c.norm()))
                                .map(|(&x, y)| (x as f64, y as f64))
                                .collect()
                        });
                    let rate_profile_pre_bp: Option<Vec<(f64, f64)>> =
                        plot_pre_bandpass_results.as_ref().map(|pre| {
                            pre.rate_range
                                .iter()
                                .zip(pre.freq_rate.iter())
                                .map(|(&x, &y)| (x as f64, y as f64))
                                .collect()
                        });
                    let freq_data: Vec<f32> =
                        plot_analysis_results.freq_range.iter().copied().collect();
                    let rate_data: Vec<f32> = plot_analysis_results.rate_range.to_vec();
                    let heatmap_func = |freq: f64, rate: f64| -> f64 {
                        let f_min = freq_data[0] as f64;
                        let f_max = *freq_data.last().unwrap() as f64;
                        let r_min = rate_data[0] as f64;
                        let r_max = *rate_data.last().unwrap() as f64;
                        if freq < f_min || freq > f_max || rate < r_min || rate > r_max {
                            return 0.0;
                        }
                        let rows = freq_rate_array.shape()[0];
                        let cols = freq_rate_array.shape()[1];
                        let freq_idx = (((freq - f_min) / (f_max - f_min)) * (rows - 1) as f64)
                            .round() as usize;
                        let rate_idx = (((rate - r_min) / (r_max - r_min)) * (cols - 1) as f64)
                            .round() as usize;
                        if freq_idx < rows && rate_idx < cols {
                            freq_rate_array[[freq_idx, rate_idx]].norm() as f64
                        } else {
                            0.0
                        }
                    };

                    let (length_key, length_val) = if !pp_flag_ranges.is_empty() {
                        let flag_str = pp_flag_ranges
                            .iter()
                            .map(|(s, e)| format!("{}-{}", s, e))
                            .collect::<Vec<String>>()
                            .join(", ");
                        (
                            "Length (flag) [s]".to_string(),
                            format!("{:.3} ({})", analysis_results.length_f32.ceil(), flag_str),
                        )
                    } else {
                        (
                            "Length [s]".to_string(),
                            format!("{:.3}", analysis_results.length_f32.ceil()),
                        )
                    };

                    let (freq_key, freq_val) = if !args.rfi.is_empty() {
                        let rfi_str = args
                            .rfi
                            .iter()
                            .map(|s| s.replace(',', "-"))
                            .collect::<Vec<String>>()
                            .join(", ");
                        (
                            "Frequency (RFI) [MHz]".to_string(),
                            format!(
                                "{:.3} ({})",
                                header.observing_frequency as f32 / 1e6,
                                rfi_str
                            ),
                        )
                    } else {
                        (
                            "Frequency [MHz]".to_string(),
                            format!("{:.3}", header.observing_frequency as f32 / 1e6),
                        )
                    };

                    let mut stat_keys = vec![
                        "Epoch (UTC)",
                        "Station 1 & 2",
                        "Source",
                        &length_key,
                        &freq_key,
                        "Peak Amp [%]",
                        "Peak Phs [deg]",
                        "Peak Freq [MHz]",
                        "SNR (1 σ [%])",
                        "Rate (residual) [mHz]",
                    ];
                    let mut stat_vals = vec![
                        analysis_results.yyyydddhhmmss1.to_string(),
                        format!("{} & {}", header.station1_name, header.station2_name),
                        analysis_results.source_name.to_string(),
                        length_val,
                        freq_val,
                        format!("{:.8e}", analysis_results.freq_max_amp * 100.0),
                        format!("{:+.5}", analysis_results.freq_phase),
                        format!("{:+.6}", analysis_results.freq_max_freq),
                        format!(
                            "{:.3} ({:.6})",
                            analysis_results.freq_snr,
                            analysis_results.freq_noise * 100.0
                        ),
                        format!("{:+.6}", analysis_results.residual_rate * 1000.0),
                    ];
                    if args.spike34m.is_some() {
                        stat_keys.push("Spike34 delay applied [sample]");
                        stat_vals.push(format!("{:+.6}", spike34_applied_delay));
                        stat_keys.push("Spike34 rate applied [mHz]");
                        stat_vals.push(format!("{:+.6}", spike34_applied_rate * 1000.0));
                        stat_keys.push("Spike34 interval residual correction");
                        stat_vals.push("applied".to_string());
                    }
                    let max_norm_freq = freq_rate_array
                        .iter()
                        .map(|c| c.norm_sqr())
                        .fold(0.0f32, f32::max)
                        .sqrt();
                    frequency_plane(
                        &freq_amp_profile,
                        freq_amp_profile_pre_bp.as_deref(),
                        &freq_phase_profile,
                        freq_phase_profile_pre_bp.as_deref(),
                        &rate_profile,
                        rate_profile_pre_bp.as_deref(),
                        heatmap_func,
                        &stat_keys.iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
                        &stat_vals.iter().map(|s| s.as_ref()).collect::<Vec<&str>>(),
                        output_filename.to_str().unwrap(),
                        bw as f64,
                        max_norm_freq as f64,
                        &args.frange,
                        freq_rate_array.shape()[0],
                        freq_rate_array.shape()[1],
                    )?;
                }
            }
        }
    }

    if !delay_tsv.is_empty() {
        if let (Some(path), Some(base)) = (&output_path, &first_output_basename) {
            let out_dir = if args.in_beam {
                path.clone()
            } else {
                path.join(format!("time_domain/len{}s", args.length))
            };
            fs::create_dir_all(&out_dir)?;
            let product = if primary_search_mode == Some("group-delay") {
                "group_delay"
            } else {
                "delay_rate_search"
            };
            let stem = insert_product_before_processing_suffixes(base, product);
            fs::write(out_dir.join(format!("{stem}.tsv")), delay_tsv)?;
        }
    }
    Ok(ProcessResult {
        header: processing_header,
        label,
        obs_time: file_start_time,
        length_arg: length,
        length_sec: length as f32 * effective_integ_time,
        wwz_times_sec,
        cumulate_len,
        cumulate_snr,
        add_plot_times,
        add_plot_amp,
        add_plot_snr,
        add_plot_phase,
        add_plot_freq,
        add_plot_noise,
        add_plot_res_delay,
        add_plot_res_rate,
        group_delay_fits,
        add_plot_complex,
    })
}

pub(crate) fn run_analysis_pipeline(
    complex_vec: &[C32],
    header: &CorHeader,
    base_args: &Args,
    search_mode: Option<&str>,
    delay_correct: f32,
    rate_correct: f32,
    acel_correct: f32,
    current_length: i32,
    physical_length: i32,
    effective_integ_time: f32,
    current_obs_time: &DateTime<Utc>,
    file_start_time: &DateTime<Utc>,
    rfi_ranges: &[(usize, usize)],
    bandpass_data: &Option<Vec<C32>>,
    keep_pre_bandpass_results: bool,
    effective_fft_point: i32,
) -> Result<AnalysisPipelineResult, Box<dyn Error>> {
    let mut temp_args = base_args.clone();
    temp_args.delay_correct = delay_correct;
    temp_args.rate_correct = rate_correct;
    temp_args.acel_correct = acel_correct;
    temp_args.jerk_correct = base_args.jerk_correct;
    temp_args.snap_correct = base_args.snap_correct;
    temp_args.search = search_mode
        .map(|mode| vec![mode.to_string()])
        .unwrap_or_default();

    // In iterative peak search, treat user-specified windows as absolute target ranges.
    // Convert them into residual windows for the current correction state.
    if search_mode == Some("peak") {
        if temp_args.drange.len() == 2 {
            temp_args.drange[0] -= delay_correct;
            temp_args.drange[1] -= delay_correct;
        }
        if temp_args.rrange.len() == 2 {
            temp_args.rrange[0] -= rate_correct;
            temp_args.rrange[1] -= rate_correct;
        }
    }

    let mut effective_fft_point = effective_fft_point;
    if effective_fft_point <= 0 {
        if current_length <= 0 {
            return Err("セクター長が 0 以下です".into());
        }
        let rows = current_length as usize;
        if rows == 0 || !complex_vec.len().is_multiple_of(rows) {
            return Err(format!(
                "複素データ長 ({}) がセクター数 ({}) の整数倍ではありません。",
                complex_vec.len(),
                rows
            )
            .into());
        }
        let fft_half = complex_vec.len() / rows;
        effective_fft_point = (fft_half * 2) as i32;
    }

    let fft_point_half = (effective_fft_point / 2) as usize;
    if fft_point_half == 0 {
        return Err("effective FFT point が不正（0）です".into());
    }
    if !complex_vec.len().is_multiple_of(fft_point_half) {
        return Err(format!(
            "複素データ長 ({}) が FFT チャンネル数 ({}) の整数倍ではありません。",
            complex_vec.len(),
            fft_point_half
        )
        .into());
    }

    if current_length > 0 && complex_vec.len() / fft_point_half != current_length as usize {
        return Err(format!(
            "与えられたセクター数 ({}) とデータから導かれる値 ({}) が一致しません。",
            current_length,
            complex_vec.len() / fft_point_half
        )
        .into());
    }

    // A searched residual rate is local to this analyzed segment. Reference
    // it to the first sample so the reported complex fringe phase and MJD/UVW
    // share the same epoch. Manual/static corrections retain their file-start
    // reference below.
    let use_window_start_phase_reference =
        search_mode == Some("peak") || base_args.primary_search_mode() == Some("peak");
    let start_time_offset_sec = if use_window_start_phase_reference {
        0.0
    } else {
        current_obs_time
            .signed_duration_since(*file_start_time)
            .num_seconds() as f32
    };

    let (mut freq_rate_array, padding_length) = if delay_correct != 0.0
        || rate_correct != 0.0
        || acel_correct != 0.0
        || base_args.jerk_correct != 0.0
        || base_args.snap_correct != 0.0
    {
        process_fft_with_phase_correction_at_frequency(
            complex_vec,
            physical_length,
            effective_fft_point,
            header.sampling_speed,
            rfi_ranges,
            1,
            rate_correct,
            delay_correct,
            acel_correct,
            base_args.jerk_correct,
            base_args.snap_correct,
            effective_integ_time,
            start_time_offset_sec,
            header.observing_frequency,
        )
    } else {
        process_fft(
            complex_vec,
            physical_length,
            effective_fft_point,
            header.sampling_speed,
            rfi_ranges,
            1,
        )
    };

    // An imported NPZ mask is defined in physical frequency-rate coordinates.
    // Apply it after the time FFT, before search/noise estimation, so marked
    // cells are exactly 0+0j rather than merely excluded from a plot.
    if let Some(mask) = base_args.rfi_npz_mask.as_deref() {
        let (frequency_count, rate_count) = freq_rate_array.dim();
        if let Some(values) = freq_rate_array.as_slice_mut() {
            mask.apply_frequency_rate(
                values,
                frequency_count,
                rate_count,
                header.sampling_speed,
                effective_fft_point,
                effective_integ_time,
            );
        }
    }

    let skip_delay_rate_ifft = base_args.frequency
        && base_args.drange.is_empty()
        && base_args.contamination.is_none()
        && !has_histogram_mode(&base_args.rfi);

    let pre_bandpass_analysis_results = if keep_pre_bandpass_results && bandpass_data.is_some() {
        let mut pre_bandpass_delay_rate_2d_data_comp = if skip_delay_rate_ifft {
            Array2::zeros((1, 1))
        } else {
            process_ifft(&freq_rate_array, effective_fft_point, padding_length)
        };
        if let Some(mask) = base_args.rfi_npz_mask.as_deref() {
            let (rate_count, delay_count) = pre_bandpass_delay_rate_2d_data_comp.dim();
            if let Some(values) = pre_bandpass_delay_rate_2d_data_comp.as_slice_mut() {
                mask.apply_delay_rate(
                    values,
                    rate_count,
                    delay_count,
                    effective_integ_time,
                    effective_fft_point,
                );
            }
        }
        Some(analyze_results(
            &freq_rate_array,
            &pre_bandpass_delay_rate_2d_data_comp,
            header,
            current_length,
            effective_integ_time,
            current_obs_time,
            padding_length,
            &temp_args,
            search_mode,
        ))
    } else {
        None
    };

    if let Some(bp_data) = &bandpass_data {
        apply_bandpass_correction(&mut freq_rate_array, bp_data);
    }

    let mut delay_rate_2d_data_comp = if skip_delay_rate_ifft {
        Array2::zeros((1, 1))
    } else {
        process_ifft(&freq_rate_array, effective_fft_point, padding_length)
    };
    if let Some(mask) = base_args.rfi_npz_mask.as_deref() {
        let (rate_count, delay_count) = delay_rate_2d_data_comp.dim();
        if let Some(values) = delay_rate_2d_data_comp.as_slice_mut() {
            mask.apply_delay_rate(
                values,
                rate_count,
                delay_count,
                effective_integ_time,
                effective_fft_point,
            );
        }
    }

    let analysis_results = analyze_results(
        &freq_rate_array,
        &delay_rate_2d_data_comp,
        header,
        current_length,
        effective_integ_time,
        current_obs_time,
        padding_length,
        &temp_args,
        search_mode,
    );

    Ok((
        analysis_results,
        (base_args.frequency || has_histogram_mode(&base_args.rfi)).then_some(freq_rate_array),
        delay_rate_2d_data_comp,
        pre_bandpass_analysis_results,
    ))
}

#[cfg(test)]
mod output_directory_tests {
    use super::frinz_output_dir;
    use std::path::{Path, PathBuf};

    #[test]
    fn all_standard_results_share_the_input_parent_frinz_directory() {
        let input = Path::new("/data/session/source.cor");
        assert_eq!(
            frinz_output_dir(input, false),
            PathBuf::from("/data/session/frinZ")
        );
    }

    #[test]
    fn inbeam_is_nested_below_the_shared_frinz_directory() {
        let input = Path::new("/data/session/source.cor");
        assert_eq!(
            frinz_output_dir(input, true),
            PathBuf::from("/data/session/frinZ/inbeamVLBI")
        );
    }
}

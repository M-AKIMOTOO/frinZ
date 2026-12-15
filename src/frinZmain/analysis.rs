// Public analysis entry points retain explicit physical quantities for call-site clarity.
#![allow(clippy::too_many_arguments)]
use chrono::{DateTime, Utc};
use ndarray::prelude::*;
use num_complex::Complex;

use crate::args::Args;
use crate::fitting;
use crate::header::CorHeader;
use crate::utils::{
    delay_rate_mask_bounds, deviation, in_delay_rate_mask, in_window, mean_deviation, mjd_cal,
    noise_mean, radec2azalt, rate_cal, rate_delay_to_lm, safe_arg, uvw_cal, window_bounds,
};

type C32 = Complex<f32>;

fn noise_and_snr(amp: f32, noise: f64) -> (f32, f32) {
    let noise = if noise.is_finite() && noise > 0.0 {
        noise
    } else {
        f64::from(f32::EPSILON)
    };
    (noise as f32, (f64::from(amp) / noise) as f32)
}

fn norm_at(data: &Array2<C32>, row: usize, col: usize) -> f32 {
    data[[row, col]].norm()
}

fn norm_sqr_at(data: &Array2<C32>, row: usize, col: usize) -> f32 {
    data[[row, col]].norm_sqr()
}

fn refine_peak_3x3_quadratic(
    surface: &Array2<C32>,
    center_rate_idx: usize,
    center_delay_idx: usize,
    rate_range: &[f32],
    delay_range: &Array1<f32>,
    rrange: &[f32],
    drange: &[f32],
    mask: Option<(f32, f32, f32, f32)>,
) -> Option<(f32, f32)> {
    let (rows, cols) = surface.dim();
    if rows < 3 || cols < 3 {
        return None;
    }
    if center_rate_idx == 0
        || center_delay_idx == 0
        || center_rate_idx + 1 >= rows
        || center_delay_idx + 1 >= cols
    {
        return None;
    }
    if rate_range.len() != rows || delay_range.len() != cols {
        return None;
    }

    let rate_bounds = window_bounds(rrange);
    let delay_bounds = window_bounds(drange);
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let r_idx = (center_rate_idx as isize + dy) as usize;
            let d_idx = (center_delay_idx as isize + dx) as usize;
            if !in_window(rate_range[r_idx], rate_bounds)
                || !in_window(delay_range[d_idx], delay_bounds)
                || in_delay_rate_mask(delay_range[d_idx], rate_range[r_idx], mask)
            {
                return None;
            }
        }
    }

    let f00 = norm_at(surface, center_rate_idx, center_delay_idx) as f64;
    let f_xm = norm_at(surface, center_rate_idx, center_delay_idx - 1) as f64;
    let f_xp = norm_at(surface, center_rate_idx, center_delay_idx + 1) as f64;
    let f_ym = norm_at(surface, center_rate_idx - 1, center_delay_idx) as f64;
    let f_yp = norm_at(surface, center_rate_idx + 1, center_delay_idx) as f64;
    let f_pp = norm_at(surface, center_rate_idx + 1, center_delay_idx + 1) as f64;
    let f_pm = norm_at(surface, center_rate_idx + 1, center_delay_idx - 1) as f64;
    let f_mp = norm_at(surface, center_rate_idx - 1, center_delay_idx + 1) as f64;
    let f_mm = norm_at(surface, center_rate_idx - 1, center_delay_idx - 1) as f64;

    let fx = 0.5 * (f_xp - f_xm);
    let fy = 0.5 * (f_yp - f_ym);
    let fxx = f_xp - 2.0 * f00 + f_xm;
    let fyy = f_yp - 2.0 * f00 + f_ym;
    let fxy = 0.25 * (f_pp - f_pm - f_mp + f_mm);

    let det = fxx * fyy - fxy * fxy;
    if !det.is_finite() || det <= 64.0 * f64::EPSILON * fxx.abs().max(fyy.abs()).powi(2) {
        return None;
    }
    // Negative definite Hessian is required for a local maximum.
    if !(fxx < 0.0 && fyy < 0.0 && det > 0.0) {
        return None;
    }

    let delta_delay_bin = -((fyy * fx) - (fxy * fy)) / det;
    let delta_rate_bin = ((fxy * fx) - (fxx * fy)) / det;
    if !delta_delay_bin.is_finite() || !delta_rate_bin.is_finite() {
        return None;
    }
    if delta_delay_bin.abs() > 1.0 || delta_rate_bin.abs() > 1.0 {
        return None;
    }

    let delay_step =
        (delay_range[center_delay_idx + 1] as f64 - delay_range[center_delay_idx - 1] as f64) * 0.5;
    let rate_step =
        (rate_range[center_rate_idx + 1] as f64 - rate_range[center_rate_idx - 1] as f64) * 0.5;
    if delay_step.abs() < 1e-12 || rate_step.abs() < 1e-12 {
        return None;
    }

    let refined_delay = delay_range[center_delay_idx] as f64 + delta_delay_bin * delay_step;
    let refined_rate = rate_range[center_rate_idx] as f64 + delta_rate_bin * rate_step;
    let refined_delay = refined_delay as f32;
    let refined_rate = refined_rate as f32;

    if !in_window(refined_delay, delay_bounds)
        || !in_window(refined_rate, rate_bounds)
        || in_delay_rate_mask(refined_delay, refined_rate, mask)
    {
        return None;
    }

    Some((refined_delay, refined_rate))
}

#[derive(Debug, Clone)]
pub struct AnalysisResults {
    // Common
    pub yyyydddhhmmss1: String,
    pub source_name: String,
    pub length_f32: f32,
    pub ant1_az: f32,
    pub ant1_el: f32,
    pub ant1_hgt: f32,
    pub ant2_az: f32,
    pub ant2_el: f32,
    pub ant2_hgt: f32,
    pub mjd: f64,
    // Delay
    pub delay_range: Array1<f32>,
    pub visibility: Array1<f32>,
    pub delay_rate: Array1<f32>,
    /// Exact complex value at the delay/rate cell used for the reported
    /// time-domain fringe result.
    pub delay_peak_complex: C32,
    pub(crate) delay_peak_cell: (f32, f32),
    pub delay_max_amp: f32,
    pub delay_phase: f32,
    pub delay_snr: f32,
    pub delay_noise: f32,
    pub residual_delay: f32,
    /// Continuous residual at the first sector epoch, or the reason the fit failed.
    pub group_delay: Option<Result<crate::search::GroupDelayEstimate, &'static str>>,
    /// Delay (samples) and rate (Hz) on the dyadic fringe search lattice.
    pub(crate) fringe_delay_rate: Option<(f64, f64)>,
    pub corrected_delay: f32,
    pub delay_offset: f32,
    // Frequency
    pub freq_max_amp: f32,
    pub freq_phase: f32,
    pub freq_freq: f32,
    pub freq_snr: f32,
    pub freq_noise: f32,
    pub freq_rate: Array1<f32>,
    pub freq_rate_spectrum: Array1<C32>,
    pub freq_range: Array1<f32>,
    pub freq_max_freq: f32,
    pub residual_rate: f32,
    pub corrected_rate: f32,
    pub rate_offset: f32,
    // Add new fields here
    // pub residual_acel: f32,
    #[allow(dead_code)]
    pub corrected_acel: f32,
    #[allow(dead_code)]
    pub corrected_jerk: f32,
    #[allow(dead_code)]
    pub corrected_snap: f32,
    // Ranges
    pub rate_range: Vec<f32>,
    // Sky Coordinates
    #[allow(dead_code)]
    pub l_coord: f64,
    #[allow(dead_code)]
    pub m_coord: f64,
}

impl AnalysisResults {
    /// Residuals in the same frame as the input to the search. A rejected
    /// continuous fit must not become a correction for subsequent data.
    pub fn fitted_delay_rate(&self) -> Result<(f64, f64), &'static str> {
        match self.group_delay {
            Some(fit) => fit.map(|f| (f.delay_samples, f.rate_hz)),
            None => Ok(self
                .fringe_delay_rate
                .unwrap_or((self.residual_delay.into(), self.residual_rate.into()))),
        }
    }
}

pub fn analyze_results(
    freq_rate_array: &Array2<C32>,
    delay_rate_array: &Array2<C32>,
    header: &CorHeader,
    length: i32,
    effective_integ_time: f32,
    obs_time: &DateTime<Utc>,
    padding_length: usize,
    args: &Args,
    search_mode: Option<&str>,
) -> AnalysisResults {
    let fft_point_half = freq_rate_array.dim().0;
    let fft_point_usize = fft_point_half * 2;
    let fft_point_f32 = fft_point_usize as f32;
    let length_f32 = length as f32;
    let padding_length_half = padding_length / 2;

    // --- Ranges ---
    let delay_range = Array::linspace(
        -(fft_point_f32 / 2.0) + 1.0,
        fft_point_f32 / 2.0,
        fft_point_usize,
    );

    let freq_step_mhz = (header.sampling_speed as f32 / header.fft_point as f32) / 1_000_000.0;
    let freq_range = Array1::from_iter((0..fft_point_half).map(|i| i as f32 * freq_step_mhz));
    let rate_range = rate_cal(padding_length as f32, effective_integ_time);
    let delay_window = window_bounds(&args.drange);
    let rate_window = window_bounds(&args.rrange);
    let freq_window = window_bounds(&args.frange);
    let keep_delay_profiles = args.plot && !args.frequency;
    let keep_freq_profiles = (args.plot && args.frequency) || !args.multi_sideband.is_empty();
    let keep_freq_spectrum =
        args.frequency || args.spectrum || args.bandpass_table || !args.multi_sideband.is_empty();
    let skip_delay_plane_analysis =
        args.frequency && args.drange.is_empty() && args.contamination.is_none();
    // --- Delay Analysis ---
    let delay_array_mean = if skip_delay_plane_analysis {
        Complex::default()
    } else {
        noise_mean(delay_rate_array.iter().copied(), delay_rate_array.len())
    };
    let mut delay_noise_raw_from_peak_scan = None;
    let delay_rate_mask = if args.frequency {
        None
    } else {
        delay_rate_mask_bounds(&args.mask)
    };

    let (peak_rate_idx, peak_delay_idx) = if skip_delay_plane_analysis {
        (padding_length_half, fft_point_half - 1)
    } else if delay_window.is_some() || rate_window.is_some() {
        let mut max_power_in_window = -1.0f32;
        let mut temp_peak_rate_idx = padding_length_half;
        let mut temp_peak_delay_idx = fft_point_half - 1;

        for (r_idx, &rate) in rate_range.iter().enumerate() {
            if in_window(rate, rate_window) {
                for d_idx in 0..delay_range.len() {
                    if in_window(delay_range[d_idx], delay_window) {
                        if in_delay_rate_mask(delay_range[d_idx], rate, delay_rate_mask) {
                            continue;
                        }
                        let current_power = norm_sqr_at(delay_rate_array, r_idx, d_idx);
                        if current_power > max_power_in_window {
                            max_power_in_window = current_power;
                            temp_peak_rate_idx = r_idx;
                            temp_peak_delay_idx = d_idx;
                        }
                    }
                }
            }
        }
        (temp_peak_rate_idx, temp_peak_delay_idx)
    } else if matches!(search_mode, Some("peak") | Some("deep") | Some("deep2")) {
        // Case 2: --search or --search_deep is specified, no window. Find the global maximum.
        let (mut max_power, mut max_r_idx, mut max_d_idx) = (0.0f32, 0, 0);
        let mut noise_abs_dev_sum = 0.0;
        for r_idx in 0..delay_rate_array.shape()[0] {
            for d_idx in 0..delay_rate_array.shape()[1] {
                let value = delay_rate_array[[r_idx, d_idx]];
                noise_abs_dev_sum += deviation(value, delay_array_mean);
                if in_delay_rate_mask(delay_range[d_idx], rate_range[r_idx], delay_rate_mask) {
                    continue;
                }
                let current_power = value.norm_sqr();
                if current_power > max_power {
                    max_power = current_power;
                    max_r_idx = r_idx;
                    max_d_idx = d_idx;
                }
            }
        }
        if !delay_rate_array.is_empty() {
            delay_noise_raw_from_peak_scan =
                Some(noise_abs_dev_sum / delay_rate_array.len() as f64);
        }
        (max_r_idx, max_d_idx)
    } else if delay_rate_mask.is_some() {
        let (mut max_power, mut max_r_idx, mut max_d_idx) =
            (0.0f32, padding_length_half, fft_point_half - 1);
        for (r_idx, &rate) in rate_range.iter().enumerate() {
            for d_idx in 0..delay_rate_array.shape()[1] {
                if in_delay_rate_mask(delay_range[d_idx], rate, delay_rate_mask) {
                    continue;
                }
                let current_power = norm_sqr_at(delay_rate_array, r_idx, d_idx);
                if current_power > max_power {
                    max_power = current_power;
                    max_r_idx = r_idx;
                    max_d_idx = d_idx;
                }
            }
        }
        (max_r_idx, max_d_idx)
    } else {
        // Case 1: No window and no --search. Use the center point (delay=0, rate=0).
        (padding_length_half, fft_point_half - 1)
    };

    let delay_peak_complex = if skip_delay_plane_analysis {
        C32::new(0.0, 0.0)
    } else {
        delay_rate_array[[peak_rate_idx, peak_delay_idx]]
    };
    let delay_max_amp = delay_peak_complex.norm();
    let delay_phase = if skip_delay_plane_analysis {
        0.0
    } else {
        safe_arg(&delay_rate_array[[peak_rate_idx, peak_delay_idx]]).to_degrees()
    };
    let delay_rate_slice = if keep_delay_profiles {
        Array1::from_iter(
            (0..delay_rate_array.shape()[0])
                .map(|r_idx| norm_at(delay_rate_array, r_idx, peak_delay_idx)),
        )
    } else {
        Array1::zeros(0)
    };
    let refined_peak_3x3 = if search_mode == Some("peak") && !args.frequency {
        refine_peak_3x3_quadratic(
            delay_rate_array,
            peak_rate_idx,
            peak_delay_idx,
            &rate_range,
            &delay_range,
            &args.rrange,
            &args.drange,
            delay_rate_mask,
        )
    } else {
        None
    };

    let mut residual_delay_val: f32 = delay_range[peak_delay_idx];
    let mut delay_offset = 0.0;
    if search_mode == Some("peak") && !skip_delay_plane_analysis {
        if let Some((refined_delay, _)) = refined_peak_3x3 {
            delay_offset = refined_delay;
            residual_delay_val = refined_delay;
        } else {
            // Fallback: 1D quadratic fitting on delay axis using center +/- 1 bins.
            let mut x_coords: Vec<f64> = Vec::new();
            let mut y_values: Vec<f64> = Vec::new();
            let delay_bounds = window_bounds(&args.drange);

            for i in -1isize..=1 {
                let current_idx = peak_delay_idx as isize + i;
                if current_idx >= 0 && current_idx < delay_range.len() as isize {
                    let d_idx = current_idx as usize;
                    let delay_val = delay_range[d_idx];
                    if in_window(delay_val, delay_bounds)
                        && !in_delay_rate_mask(
                            delay_val,
                            rate_range[peak_rate_idx],
                            delay_rate_mask,
                        )
                    {
                        x_coords.push(delay_val as f64);
                        y_values.push(norm_at(delay_rate_array, peak_rate_idx, d_idx) as f64);
                    }
                }
            }

            if x_coords.len() >= 3 {
                if let Ok(fit_result) = fitting::fit_quadratic_least_squares(&x_coords, &y_values) {
                    delay_offset = fit_result.peak_x as f32;
                    residual_delay_val = delay_offset;
                } else {
                    eprintln!("Warning: Quadratic fitting for delay failed. Using original peak.");
                }
            }
        }
    }

    let (delay_noise, delay_snr) = if skip_delay_plane_analysis {
        (f32::EPSILON, 0.0)
    } else {
        let noise = delay_noise_raw_from_peak_scan.unwrap_or_else(|| {
            mean_deviation(
                delay_rate_array.iter().copied(),
                delay_array_mean,
                delay_rate_array.len(),
            )
        });
        noise_and_snr(delay_max_amp, noise)
    };
    let visibility = if keep_delay_profiles {
        Array1::from_iter(
            (0..delay_rate_array.shape()[1])
                .map(|d_idx| norm_at(delay_rate_array, peak_rate_idx, d_idx)),
        )
    } else {
        Array1::zeros(0)
    };

    let mut residual_rate_val: f32;
    let mut rate_offset = 0.0;

    // --- Frequency Analysis ---

    let (peak_freq_row_idx, peak_rate_col_idx) = if !args.frequency {
        let peak_rate_col_idx = peak_rate_idx.min(freq_rate_array.shape()[1].saturating_sub(1));
        (0, peak_rate_col_idx)
    } else if rate_window.is_some() || freq_window.is_some() {
        let mut max_power_in_window = -1.0f32;
        let mut temp_peak_freq_row_idx = 0;
        let mut temp_peak_rate_col_idx = padding_length_half;

        for (r_idx, &rate) in rate_range.iter().enumerate() {
            if in_window(rate, rate_window) {
                for f_idx in 0..freq_range.len() {
                    let freq_mhz = freq_range[f_idx];
                    if !in_window(freq_mhz, freq_window) {
                        continue;
                    }
                    let current_power = norm_sqr_at(freq_rate_array, f_idx, r_idx);
                    if current_power > max_power_in_window {
                        max_power_in_window = current_power;
                        temp_peak_freq_row_idx = f_idx;
                        temp_peak_rate_col_idx = r_idx;
                    }
                }
            }
        }
        (temp_peak_freq_row_idx, temp_peak_rate_col_idx)
    } else if matches!(search_mode, Some("peak") | Some("deep") | Some("deep2")) {
        // Case 2: --search or --search_deep is specified, no window. Find the global maximum.
        let (mut max_power, mut max_f_idx, mut max_r_idx) = (0.0f32, 0, 0);
        for f_idx in 0..freq_rate_array.shape()[0] {
            for r_idx in 0..freq_rate_array.shape()[1] {
                let current_power = norm_sqr_at(freq_rate_array, f_idx, r_idx);
                if current_power > max_power {
                    max_power = current_power;
                    max_f_idx = f_idx;
                    max_r_idx = r_idx;
                }
            }
        }
        (max_f_idx, max_r_idx)
    } else {
        // Case 1: No window and no --search. Use the center point (rate=0) and find max frequency.
        let (max_f_idx, _) =
            (0..freq_rate_array.shape()[0]).fold((0, 0.0f32), |(i_max, v_max), i| {
                let v = norm_sqr_at(freq_rate_array, i, padding_length_half);
                if v > v_max {
                    (i, v)
                } else {
                    (i_max, v_max)
                }
            });
        (max_f_idx, padding_length_half)
    };

    let freq_max_amp = if args.frequency {
        norm_at(freq_rate_array, peak_freq_row_idx, peak_rate_col_idx)
    } else {
        0.0
    };
    let freq_phase = if args.frequency {
        safe_arg(&freq_rate_array[[peak_freq_row_idx, peak_rate_col_idx]]).to_degrees()
    } else {
        0.0
    };
    let mut freq_freq = freq_range[peak_freq_row_idx];

    // Calculate noise from regions away from the peak rate
    let freq_noise_raw = if args.frequency {
        let peak_rate_hz = rate_range[peak_rate_col_idx];
        let noise_rate_threshold = 0.1; // Hz

        let noise_rates: Vec<bool> = rate_range
            .iter()
            .map(|&rate| (rate - peak_rate_hz).abs() > noise_rate_threshold)
            .collect();
        let noise_count =
            noise_rates.iter().filter(|&&included| included).count() * freq_rate_array.nrows();
        if noise_count > 0 {
            let samples = || {
                freq_rate_array
                    .outer_iter()
                    .flat_map(|row| row.into_iter().zip(&noise_rates))
                    .filter_map(|(&value, &included)| included.then_some(value))
            };
            let mean = noise_mean(samples(), noise_count);
            mean_deviation(samples(), mean, noise_count)
        } else {
            // Fallback to old method if no noise region is found
            eprintln!("Warning: Could not find noise region for frequency SNR calculation. Falling back to old method.");
            let mean = noise_mean(freq_rate_array.iter().copied(), freq_rate_array.len());
            mean_deviation(freq_rate_array.iter().copied(), mean, freq_rate_array.len())
        }
    } else {
        f64::from(f32::EPSILON)
    };

    if args.frequency && search_mode == Some("peak") {
        let center_idx = peak_freq_row_idx as isize;
        if center_idx > 0 && center_idx + 1 < freq_range.len() as isize {
            let left_idx = (center_idx - 1) as usize;
            let mid_idx = center_idx as usize;
            let right_idx = (center_idx + 1) as usize;

            let y_left = norm_at(freq_rate_array, left_idx, peak_rate_col_idx) as f64;
            let y_mid = norm_at(freq_rate_array, mid_idx, peak_rate_col_idx) as f64;
            let y_right = norm_at(freq_rate_array, right_idx, peak_rate_col_idx) as f64;

            let is_local_max = y_mid.is_finite()
                && y_left.is_finite()
                && y_right.is_finite()
                && y_mid >= y_left
                && y_mid >= y_right;
            let side_max = y_left.max(y_right);
            // For near-delta peaks at very high frequency resolution, 3-point quadratic fitting
            // becomes numerically unstable and adds little value. Skip fitting in that regime.
            let is_delta_like = y_mid > 0.0 && (side_max / y_mid) < 0.02;

            if is_local_max && !is_delta_like {
                let x_coords = vec![
                    freq_range[left_idx] as f64,
                    freq_range[mid_idx] as f64,
                    freq_range[right_idx] as f64,
                ];
                let y_values = vec![y_left, y_mid, y_right];
                if let Ok(fit_result) = fitting::fit_quadratic_least_squares(&x_coords, &y_values) {
                    let x_min = x_coords[0].min(x_coords[2]);
                    let x_max = x_coords[0].max(x_coords[2]);
                    if fit_result.peak_x >= x_min
                        && fit_result.peak_x <= x_max
                        && in_window(fit_result.peak_x as f32, freq_window)
                    {
                        freq_freq = fit_result.peak_x as f32;
                    }
                }
            }
        }
    }

    let (freq_noise, freq_snr) = noise_and_snr(freq_max_amp, freq_noise_raw);
    let freq_rate = if keep_freq_profiles {
        Array1::from_iter(
            (0..freq_rate_array.shape()[1])
                .map(|r_idx| norm_at(freq_rate_array, peak_freq_row_idx, r_idx)),
        )
    } else {
        Array1::zeros(0)
    };
    let freq_rate_spectrum = if keep_freq_spectrum {
        freq_rate_array.column(peak_rate_col_idx).to_owned()
    } else {
        Array1::zeros(0)
    };

    // Set the final residual_rate_val based on the mode
    if args.frequency {
        residual_rate_val = rate_range[peak_rate_col_idx];
    } else {
        residual_rate_val = rate_range[peak_rate_idx];
    };

    if search_mode == Some("peak") {
        if length == 1 {
            // When the actual integration has only one row, rate fitting is unstable,
            // so force residual_rate to 0 even if the user did not pass --length 1.
            //eprintln!("Warning: Rate fitting is skipped because --length is 1. Residual rate is set to 0.");
            residual_rate_val = 0.0;
            rate_offset = 0.0;
        } else if args.frequency {
            let mut x_coords: Vec<f64> = Vec::new();
            let mut y_values: Vec<f64> = Vec::new();
            let rate_bounds = window_bounds(&args.rrange);
            for i in -1isize..=1 {
                let current_idx = peak_rate_col_idx as isize + i;
                if current_idx >= 0 && current_idx < rate_range.len() as isize {
                    let r_idx = current_idx as usize;
                    let rate_val = rate_range[r_idx];
                    if in_window(rate_val, rate_bounds) {
                        x_coords.push(rate_val as f64);
                        y_values.push(norm_at(freq_rate_array, peak_freq_row_idx, r_idx) as f64);
                    }
                }
            }

            let rate_scale_factor = (10.0 * padding_length as f64) * effective_integ_time as f64;
            let scaled_x_coords: Vec<f64> =
                x_coords.iter().map(|&x| x * rate_scale_factor).collect();

            if scaled_x_coords.len() >= 3 {
                if let Ok(fit_result) =
                    fitting::fit_quadratic_least_squares(&scaled_x_coords, &y_values)
                {
                    rate_offset = (fit_result.peak_x / rate_scale_factor) as f32;
                    residual_rate_val = rate_offset;
                }
            }
        } else if let Some((_, refined_rate)) = refined_peak_3x3 {
            rate_offset = refined_rate;
            residual_rate_val = refined_rate;
        } else {
            let mut x_coords: Vec<f64> = Vec::new();
            let mut y_values: Vec<f64> = Vec::new();
            let rate_bounds = window_bounds(&args.rrange);
            for i in -1isize..=1 {
                let current_idx = peak_rate_idx as isize + i;
                if current_idx >= 0 && current_idx < rate_range.len() as isize {
                    let r_idx = current_idx as usize;
                    let rate_val = rate_range[r_idx];
                    if in_window(rate_val, rate_bounds)
                        && !in_delay_rate_mask(
                            delay_range[peak_delay_idx],
                            rate_val,
                            delay_rate_mask,
                        )
                    {
                        x_coords.push(rate_val as f64);
                        y_values.push(delay_rate_array[[r_idx, peak_delay_idx]].norm() as f64);
                    }
                }
            }

            let rate_scale_factor = (10.0 * padding_length as f64) * effective_integ_time as f64;
            let scaled_x_coords: Vec<f64> =
                x_coords.iter().map(|&x| x * rate_scale_factor).collect();

            if scaled_x_coords.len() >= 3 {
                if let Ok(fit_result) =
                    fitting::fit_quadratic_least_squares(&scaled_x_coords, &y_values)
                {
                    rate_offset = (fit_result.peak_x / rate_scale_factor) as f32;
                    residual_rate_val = rate_offset;
                }
            }
        }
    }

    // --- Sky Coordinate Calculation ---
    let (u, v, _w, du_dt, dv_dt) = uvw_cal(
        header.station1_position,
        header.station2_position,
        *obs_time,
        header.source_position_ra,
        header.source_position_dec,
        true,
    );

    let (l_coord, m_coord) = rate_delay_to_lm(
        residual_rate_val as f64,
        residual_delay_val as f64,
        header,
        u,
        v,
        du_dt,
        dv_dt,
    );

    // --- Antenna Az/El Calculation ---
    let (ant1_az, ant1_el, ant1_hgt) = radec2azalt(
        [
            header.station1_position[0] as f32,
            header.station1_position[1] as f32,
            header.station1_position[2] as f32,
        ],
        *obs_time,
        header.source_position_ra as f32,
        header.source_position_dec as f32,
    );
    let (ant2_az, ant2_el, ant2_hgt) = radec2azalt(
        [
            header.station2_position[0] as f32,
            header.station2_position[1] as f32,
            header.station2_position[2] as f32,
        ],
        *obs_time,
        header.source_position_ra as f32,
        header.source_position_dec as f32,
    );

    AnalysisResults {
        yyyydddhhmmss1: obs_time.format("%Y/%j %H:%M:%S%.f").to_string(),
        source_name: header.source_name.clone(),
        length_f32,
        ant1_az,
        ant1_el,
        ant1_hgt,
        ant2_az,
        ant2_el,
        ant2_hgt,
        mjd: mjd_cal(*obs_time),
        delay_peak_cell: (delay_range[peak_delay_idx], rate_range[peak_rate_idx]),
        delay_range,
        visibility,
        delay_rate: delay_rate_slice,
        delay_peak_complex,
        delay_max_amp,
        delay_phase,
        delay_snr,
        delay_noise,
        residual_delay: residual_delay_val,
        group_delay: None,
        fringe_delay_rate: None,
        corrected_delay: args.delay_correct,
        delay_offset,
        freq_max_amp,
        freq_phase,
        freq_freq,
        freq_snr,
        freq_noise,
        freq_rate,
        freq_rate_spectrum,
        freq_range,
        freq_max_freq: freq_freq,
        residual_rate: residual_rate_val,
        corrected_rate: args.rate_correct,
        rate_offset,
        // Initialize new fields
        // residual_acel: 0.0, // Placeholder
        corrected_acel: args.acel_correct,
        corrected_jerk: args.jerk_correct,
        corrected_snap: args.snap_correct,
        rate_range,
        l_coord,
        m_coord,
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn weak_peak_preserves_sub_bin_position() {
        let axis = [-1., 0., 1.];
        for scale in [1.0, 1e-8] {
            let plane = Array2::from_shape_fn((3, 3), |(r, d)| {
                let x = d as f32 - 1.25;
                let y = r as f32 - 0.875;
                C32::new(scale * (6.0 - x * x - y * y), 0.0)
            });
            let (delay, rate) =
                refine_peak_3x3_quadratic(&plane, 1, 1, &axis, &arr1(&axis), &[], &[], None)
                    .unwrap();
            assert!((delay - 0.25).abs() < 1e-5);
            assert!((rate + 0.125).abs() < 1e-5);
        }
    }

    #[test]
    fn mean_and_snr_keep_precision_until_output() {
        let a = C32::new(1.0, -1.0);
        let tiny = a * 1e-8;
        assert_eq!(
            noise_mean([a, tiny, -a].into_iter(), 3),
            crate::utils::widen(tiny) / 3.0
        );

        // Rounding the noise to f32 before division would give exactly 1.
        let noise = 1.0 + 5e-8;
        let (level, snr) = noise_and_snr(1.0, noise);
        assert_eq!(level, 1.0);
        assert_eq!(snr, (1.0 / noise) as f32);
        assert!(snr < 1.0);
    }

    #[test]
    fn noise_retains_small_deviations_after_large_values() {
        let mut plane = Array2::from_elem((1, 4096), C32::new(1e-8, 0.0));
        plane[[0, 0]] = C32::new(1.0, 0.0);
        let expected = ((1.0 + 4095.0 * 1e-8) / 4096.0) as f32;
        assert_eq!(
            crate::utils::noise_level(plane.view(), C32::default()),
            expected
        );
    }
}

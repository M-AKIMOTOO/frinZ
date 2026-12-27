// FFT kernels intentionally expose axis/correction parameters separately.
#![allow(clippy::too_many_arguments)]
use ndarray::prelude::*;
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

type C32 = Complex<f32>;
type C64 = Complex<f64>;
type FftPlanCache = Mutex<HashMap<(usize, bool), Arc<dyn Fft<f32>>>>;

static FFT_PLAN_CACHE: OnceLock<FftPlanCache> = OnceLock::new();

pub(crate) fn cached_fft_plan(len: usize, inverse: bool) -> Arc<dyn Fft<f32>> {
    let cache = FFT_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(plan) = cache
        .lock()
        .expect("FFT plan cache poisoned")
        .get(&(len, inverse))
        .cloned()
    {
        return plan;
    }

    let mut planner = FftPlanner::new();
    let plan = if inverse {
        planner.plan_fft_inverse(len)
    } else {
        planner.plan_fft_forward(len)
    };
    cache
        .lock()
        .expect("FFT plan cache poisoned")
        .insert((len, inverse), plan.clone());
    plan
}

#[derive(Clone, Copy)]
struct PhaseCorrection {
    rate_hz: f64,
    delay_samples: f64,
    acel_hz: f32,
    jerk_hz_per_s2: f32,
    snap_hz_per_s3: f32,
    effective_integration_length: f32,
    start_time_offset_sec: f32,
    /// Frequency at which rate/acel/jerk/snap are defined. The .cor header
    /// stores the lower edge of the observed band here.
    reference_frequency_hz: f64,
}

impl PhaseCorrection {
    fn is_enabled(self) -> bool {
        self.rate_hz != 0.0
            || self.delay_samples != 0.0
            || self.acel_hz != 0.0
            || self.jerk_hz_per_s2 != 0.0
            || self.snap_hz_per_s3 != 0.0
    }

    fn is_valid_for(self, sampling_speed: u32, fft_point: u32) -> bool {
        self.is_enabled()
            && sampling_speed > 0
            && fft_point >= 2
            && (self.effective_integration_length as f64).abs() > 1e-9
    }
}

enum PhaseTimes<'a> {
    Uniform,
    Recorded {
        offsets_sec: &'a [f64],
        channel_origin_bins: f64,
    },
}

struct RowPhase {
    channel_step: C64,
    channel_factor: C64,
    row_factor: C32,
}

impl RowPhase {
    fn advance(&mut self) {
        self.channel_factor *= self.channel_step;
    }

    fn correct(&self, sample: C32) -> C32 {
        let channel = C32::new(self.channel_factor.re as f32, self.channel_factor.im as f32);
        sample * (self.row_factor * channel)
    }
}

/// Round only the display grid. The signal and its normalization keep the
/// original integration length, including when the plot multiplier is one.
#[derive(Clone, Copy)]
pub enum RatePadding {
    Native(u32),
    Plot(u32),
}

impl From<u32> for RatePadding {
    fn from(factor: u32) -> Self {
        Self::Native(factor)
    }
}

impl RatePadding {
    fn fft_len(self, rows: usize) -> usize {
        let rows = rows.max(1);
        let (base, factor) = match self {
            Self::Native(factor) => (rows, factor),
            Self::Plot(factor) => (
                rows.checked_next_power_of_two()
                    .expect("rate FFT length overflow"),
                factor,
            ),
        };
        base.checked_mul(factor.max(1) as usize)
            .expect("rate FFT length overflow")
    }
}

pub fn process_fft(
    complex_vec: &[C32],
    physical_length: i32,
    fft_point: i32,
    sampling_speed: i32,
    rfi_ranges: &[(usize, usize)],
    rate_padding: impl Into<RatePadding>,
) -> (Array2<C32>, usize) {
    process_fft_impl(
        complex_vec,
        physical_length,
        fft_point,
        sampling_speed,
        rfi_ranges,
        rate_padding,
        None,
    )
}

/// Backward-compatible narrow-band correction. Prefer
/// `process_fft_with_phase_correction_at_frequency` when the observing
/// frequency is known so rate-derived delay drift is also removed.
#[allow(dead_code)]
pub fn process_fft_with_phase_correction(
    complex_vec: &[C32],
    physical_length: i32,
    fft_point: i32,
    sampling_speed: i32,
    rfi_ranges: &[(usize, usize)],
    rate_padding: u32,
    rate_hz_for_correction: f32,
    delay_samples_for_correction: f32,
    acel_hz_for_correction: f32,
    jerk_hz_per_s2_for_correction: f32,
    snap_hz_per_s3_for_correction: f32,
    effective_integration_length: f32,
    start_time_offset_sec: f32,
) -> (Array2<C32>, usize) {
    process_fft_with_phase_correction_at_frequency(
        complex_vec,
        physical_length,
        fft_point,
        sampling_speed,
        rfi_ranges,
        rate_padding,
        rate_hz_for_correction,
        delay_samples_for_correction,
        acel_hz_for_correction,
        jerk_hz_per_s2_for_correction,
        snap_hz_per_s3_for_correction,
        effective_integration_length,
        start_time_offset_sec,
        0.0,
    )
}

pub fn process_fft_with_phase_correction_at_frequency(
    complex_vec: &[C32],
    physical_length: i32,
    fft_point: i32,
    sampling_speed: i32,
    rfi_ranges: &[(usize, usize)],
    rate_padding: impl Into<RatePadding>,
    rate_hz_for_correction: impl Into<f64>,
    delay_samples_for_correction: impl Into<f64>,
    acel_hz_for_correction: f32,
    jerk_hz_per_s2_for_correction: f32,
    snap_hz_per_s3_for_correction: f32,
    effective_integration_length: f32,
    start_time_offset_sec: f32,
    reference_frequency_hz: f64,
) -> (Array2<C32>, usize) {
    let phase = PhaseCorrection {
        rate_hz: rate_hz_for_correction.into(),
        delay_samples: delay_samples_for_correction.into(),
        acel_hz: acel_hz_for_correction,
        jerk_hz_per_s2: jerk_hz_per_s2_for_correction,
        snap_hz_per_s3: snap_hz_per_s3_for_correction,
        effective_integration_length,
        start_time_offset_sec,
        reference_frequency_hz,
    };
    process_fft_impl(
        complex_vec,
        physical_length,
        fft_point,
        sampling_speed,
        rfi_ranges,
        rate_padding,
        Some((phase, PhaseTimes::Uniform)),
    )
}

/// Apply the phase model while loading the rate FFT, using the recorded
/// sector times instead of correcting a copy of the input spectrum.
pub(crate) fn process_fft_with_phase_correction_at_times(
    complex_vec: &[C32],
    physical_length: i32,
    fft_point: i32,
    sampling_speed: i32,
    rfi_ranges: &[(usize, usize)],
    rate_padding: impl Into<RatePadding>,
    rate_hz: f64,
    delay_samples: f64,
    acel_hz: f32,
    jerk_hz_per_s2: f32,
    snap_hz_per_s3: f32,
    offsets_sec: &[f64],
    reference_frequency_hz: f64,
    channel_origin_bins: f64,
) -> (Array2<C32>, usize) {
    let phase = PhaseCorrection {
        rate_hz,
        delay_samples,
        acel_hz,
        jerk_hz_per_s2,
        snap_hz_per_s3,
        effective_integration_length: 1.0,
        start_time_offset_sec: 0.0,
        reference_frequency_hz,
    };
    process_fft_impl(
        complex_vec,
        physical_length,
        fft_point,
        sampling_speed,
        rfi_ranges,
        rate_padding,
        Some((
            phase,
            PhaseTimes::Recorded {
                offsets_sec,
                channel_origin_bins,
            },
        )),
    )
}

fn process_fft_impl(
    complex_vec: &[C32],
    physical_length: i32,
    fft_point: i32,
    sampling_speed: i32,
    rfi_ranges: &[(usize, usize)],
    rate_padding: impl Into<RatePadding>,
    phase_correction: Option<(PhaseCorrection, PhaseTimes<'_>)>,
) -> (Array2<C32>, usize) {
    let fft_point_half = (fft_point / 2) as usize;
    let rows = if fft_point_half == 0 {
        0
    } else {
        complex_vec.len() / fft_point_half
    };
    let signal_rows = if physical_length > 0 {
        rows.min(physical_length as usize)
    } else {
        rows
    };
    let padding_length = rate_padding.into().fft_len(rows);
    let fftshift_split = padding_length.div_ceil(2);
    let length_f32 = if physical_length > 0 {
        physical_length as f32
    } else {
        1.0
    };
    let fft_scale = if length_f32 > 0.0 {
        fft_point as f32 / length_f32
    } else {
        1.0
    };
    let bandwidth_hz = sampling_speed as f32 / 2.0;
    let bandwidth_mhz = bandwidth_hz / 1_000_000.0;
    let power_scale = if bandwidth_mhz > 0.0 {
        512.0 / bandwidth_mhz
    } else {
        1.0
    };
    let scale_factor = fft_scale * power_scale;

    let fft = cached_fft_plan(padding_length, false);

    let mut freq_rate_data = Vec::<C32>::with_capacity(
        fft_point_half
            .checked_mul(padding_length)
            .expect("rate FFT dimensions overflow"),
    );
    let mut fft_exe = vec![C32::new(0.0, 0.0); padding_length];
    let mut fft_scratch = vec![C32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut rfi_mask = vec![false; fft_point_half];
    for &(min, max) in rfi_ranges {
        if min >= fft_point_half {
            continue;
        }
        let end = max.min(fft_point_half.saturating_sub(1));
        if end < min {
            continue;
        }
        rfi_mask[min..=end].fill(true);
    }

    let mut phase_factors = phase_correction.and_then(|(phase, times)| match times {
        PhaseTimes::Uniform => {
            build_phase_factors(phase, signal_rows, sampling_speed as u32, fft_point as u32)
        }
        PhaseTimes::Recorded {
            offsets_sec,
            channel_origin_bins,
        } if offsets_sec.len() == signal_rows => build_phase_factors_at_times(
            phase,
            sampling_speed as u32,
            fft_point as u32,
            offsets_sec.iter().copied(),
            channel_origin_bins,
        ),
        PhaseTimes::Recorded { .. } => None,
    });

    // Channel zero is excluded from the search.
    freq_rate_data.resize(fft_point_half.min(1) * padding_length, C32::default());
    for (channel, masked) in rfi_mask.into_iter().enumerate().skip(1) {
        if masked {
            if let Some(phases) = &mut phase_factors {
                for phase in phases {
                    phase.advance();
                }
            }
            freq_rate_data.resize(freq_rate_data.len() + padding_length, C32::default());
            continue;
        }

        let samples = complex_vec
            .chunks_exact(fft_point_half)
            .map(|row| row[channel]);
        let (signal, zero_padding) = fft_exe.split_at_mut(signal_rows);
        if let Some(phases) = &mut phase_factors {
            for ((value, sample), phase) in signal.iter_mut().zip(samples).zip(phases) {
                phase.advance();
                *value = phase.correct(sample);
            }
        } else {
            for (value, sample) in signal.iter_mut().zip(samples) {
                *value = sample;
            }
        }
        zero_padding.fill(C32::default());

        fft.process_with_scratch(&mut fft_exe, &mut fft_scratch);

        let (first_half, second_half) = fft_exe.split_at(fftshift_split);
        freq_rate_data.extend(
            second_half
                .iter()
                .chain(first_half)
                .map(|&bin| bin * scale_factor),
        );
    }

    let freq_rate_array = Array2::from_shape_vec((fft_point_half, padding_length), freq_rate_data)
        .expect("rate FFT shape matches its output buffer");
    (freq_rate_array, padding_length)
}

fn build_phase_factors(
    phase: PhaseCorrection,
    rows: usize,
    sampling_speed: u32,
    fft_point: u32,
) -> Option<Vec<RowPhase>> {
    let times_sec = (0..rows).map(|row_idx| {
        row_idx as f64 * phase.effective_integration_length as f64
            + phase.start_time_offset_sec as f64
    });
    build_phase_factors_at_times(phase, sampling_speed, fft_point, times_sec, 0.0)
}

fn build_phase_factors_at_times(
    phase: PhaseCorrection,
    sampling_speed: u32,
    fft_point: u32,
    times_sec: impl ExactSizeIterator<Item = f64>,
    channel_origin_bins: f64,
) -> Option<Vec<RowPhase>> {
    if !phase.is_valid_for(sampling_speed, fft_point) {
        return None;
    }

    let freq_resolution_hz = sampling_speed as f64 / fft_point as f64;
    let delay_seconds = phase.delay_samples / sampling_speed as f64;
    let use_wideband_rate = phase.reference_frequency_hz.is_finite()
        && phase.reference_frequency_hz.abs() > f64::EPSILON;
    // rate/acel/... are phase derivatives at reference_frequency_hz. For a
    // channel offset f, the Taylor phase is
    //
    //   2 pi [ f*tau_0 + (1 + f/nu_ref) P(t) ],
    //
    // where P(t)=rate*t + acel*t^2/2 + ... . The f*P(t)/nu_ref term is the
    // delay drift implied by the rate and is important for long integrations.
    let origin_hz = channel_origin_bins * freq_resolution_hz;
    let origin_fraction = if use_wideband_rate {
        origin_hz / phase.reference_frequency_hz
    } else {
        0.0
    };
    Some(
        times_sec
            .map(|time_sec| {
                let cycles = phase.rate_hz * time_sec
                    + 0.5 * phase.acel_hz as f64 * time_sec.powi(2)
                    + (phase.jerk_hz_per_s2 as f64 / 6.0) * time_sec.powi(3)
                    + (phase.snap_hz_per_s3 as f64 / 24.0) * time_sec.powi(4);
                let time_varying_delay = if use_wideband_rate {
                    cycles / phase.reference_frequency_hz
                } else {
                    0.0
                };
                let step_angle =
                    -2.0 * PI * (delay_seconds + time_varying_delay) * freq_resolution_hz;
                let row_angle =
                    -2.0 * PI * (cycles + origin_hz * delay_seconds + cycles * origin_fraction);
                RowPhase {
                    channel_step: C64::new(step_angle.cos(), step_angle.sin()),
                    channel_factor: C64::new(1.0, 0.0),
                    row_factor: C32::new(row_angle.cos() as f32, row_angle.sin() as f32),
                }
            })
            .collect(),
    )
}

pub fn process_ifft(
    freq_rate_array: &Array2<C32>,
    fft_point: i32,
    padding_length: usize,
) -> Array2<C32> {
    process_ifft_with_delay_padding(freq_rate_array, fft_point, padding_length, 1)
}

/// Transform the frequency axis to delay with optional zero padding.
///
/// Padding interpolates the delay spectrum without changing its physical
/// range. Dividing by the unpadded FFT size keeps amplitudes identical at
/// the original integer-delay samples.
pub fn process_ifft_with_delay_padding(
    freq_rate_array: &Array2<C32>,
    fft_point: i32,
    padding_length: usize,
    delay_padding: usize,
) -> Array2<C32> {
    let mut transform = DelayTransform::new(fft_point as usize, delay_padding);
    let delay_count = transform.buffer.len();
    let output_len = padding_length
        .checked_mul(delay_count)
        .expect("delay IFFT dimensions overflow");
    assert!(freq_rate_array.ncols() <= padding_length);
    // Each rate column is independent. Bound the number of workspaces even
    // when the caller's Rayon pool has many workers.
    let columns = freq_rate_array.ncols();
    if columns >= 8 && columns * delay_count >= 262_144 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let batch = columns.div_ceil(rayon::current_num_threads().min(8));
        let mut output = vec![C32::default(); output_len];
        output[..columns * delay_count]
            .par_chunks_mut(batch * delay_count)
            .enumerate()
            .for_each(|(block, rows)| {
                let mut local = DelayTransform::new(fft_point as usize, delay_padding);
                for (i, row) in rows.chunks_exact_mut(delay_count).enumerate() {
                    let column = freq_rate_array.column(block * batch + i);
                    for (dst, value) in row.iter_mut().zip(local.delay_bins(column)) {
                        *dst = value;
                    }
                }
            });
        return Array2::from_shape_vec((padding_length, delay_count), output).unwrap();
    }
    let mut delay_rate_data = Vec::with_capacity(output_len);
    for column in freq_rate_array.columns() {
        delay_rate_data.extend(transform.delay_bins(column));
    }
    delay_rate_data.resize(output_len, C32::default());
    Array2::from_shape_vec((padding_length, delay_count), delay_rate_data)
        .expect("delay IFFT shape matches its output buffer")
}

/// Reuse one rate column's IFFT workspace. Both the peak scan and the full
/// delay plane read bins in the physical order [-N/2 + 1, ..., N/2].
pub(crate) struct DelayTransform {
    ifft: Arc<dyn Fft<f32>>,
    buffer: Vec<C32>,
    scratch: Vec<C32>,
    scale: f32,
}

impl DelayTransform {
    pub(crate) fn new(fft_point: usize, delay_padding: usize) -> Self {
        let len = fft_point.saturating_mul(delay_padding.max(1));
        let ifft = cached_fft_plan(len, true);
        Self {
            scratch: vec![C32::default(); ifft.get_inplace_scratch_len()],
            ifft,
            buffer: vec![C32::default(); len],
            scale: fft_point as f32,
        }
    }

    pub(crate) fn delay_bins(
        &mut self,
        column: ArrayView1<'_, C32>,
    ) -> impl Iterator<Item = C32> + '_ {
        let count = column.len().min(self.buffer.len());
        for (dst, &value) in self.buffer[..count].iter_mut().zip(column) {
            *dst = value;
        }
        self.buffer[count..].fill(C32::default());
        self.ifft
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        let (first, second) = self.buffer.split_at(self.buffer.len() / 2);
        let scale = self.scale;
        first
            .iter()
            .rev()
            .chain(second.iter().rev())
            .map(move |&v| v / scale)
    }
}

pub fn perform_ifft_on_vec(input: &[C32], ifft_size: usize) -> Vec<C32> {
    assert!(input.len() <= ifft_size);
    DelayTransform::new(ifft_size, 1)
        .delay_bins(ArrayView1::from(input))
        .collect()
}

/// Backward-compatible narrow-band correction. Prefer
/// `apply_phase_correction_in_place_at_frequency` when the observing
/// frequency is known so rate-derived delay drift is also removed.
#[allow(dead_code)]
pub fn apply_phase_correction_in_place(
    data: &mut [C32],
    fft_point_half: usize,
    rate_hz_for_correction: f32,
    delay_samples_for_correction: f32,
    acel_hz_for_correction: f32,
    jerk_hz_per_s2_for_correction: f32,
    snap_hz_per_s3_for_correction: f32,
    effective_integration_length: f32,
    sampling_speed: u32,
    fft_point: u32,
    start_time_offset_sec: f32,
) {
    apply_phase_correction_in_place_at_frequency(
        data,
        fft_point_half,
        rate_hz_for_correction,
        delay_samples_for_correction,
        acel_hz_for_correction,
        jerk_hz_per_s2_for_correction,
        snap_hz_per_s3_for_correction,
        effective_integration_length,
        sampling_speed,
        fft_point,
        start_time_offset_sec,
        0.0,
    );
}

pub fn apply_phase_correction_in_place_at_frequency(
    data: &mut [C32],
    fft_point_half: usize,
    rate_hz_for_correction: f32,
    delay_samples_for_correction: f32,
    acel_hz_for_correction: f32,
    jerk_hz_per_s2_for_correction: f32,
    snap_hz_per_s3_for_correction: f32,
    effective_integration_length: f32,
    sampling_speed: u32,
    fft_point: u32,
    start_time_offset_sec: f32,
    reference_frequency_hz: f64,
) {
    if data.is_empty() || fft_point_half == 0 || !data.len().is_multiple_of(fft_point_half) {
        return;
    }

    let rows = data.len() / fft_point_half;
    let phase = PhaseCorrection {
        rate_hz: rate_hz_for_correction.into(),
        delay_samples: delay_samples_for_correction.into(),
        acel_hz: acel_hz_for_correction,
        jerk_hz_per_s2: jerk_hz_per_s2_for_correction,
        snap_hz_per_s3: snap_hz_per_s3_for_correction,
        effective_integration_length,
        start_time_offset_sec,
        reference_frequency_hz,
    };
    let Some(phases) = build_phase_factors(phase, rows, sampling_speed, fft_point) else {
        return;
    };

    apply_phase_factors_in_place(data, fft_point_half, phases);
}

/// Apply the same wideband Taylor correction at explicitly recorded sector
/// times. Unlike a uniform row grid, these offsets retain observation gaps.
pub(crate) fn apply_phase_correction_in_place_at_times(
    data: &mut [C32],
    fft_point_half: usize,
    rate_hz_for_correction: impl Into<f64>,
    delay_samples_for_correction: impl Into<f64>,
    acel_hz_for_correction: f32,
    jerk_hz_per_s2_for_correction: f32,
    snap_hz_per_s3_for_correction: f32,
    sampling_speed: u32,
    fft_point: u32,
    times_sec: &[f64],
    reference_frequency_hz: f64,
    channel_origin_bins: f64,
) {
    if data.is_empty()
        || fft_point_half == 0
        || !data.len().is_multiple_of(fft_point_half)
        || data.len() / fft_point_half != times_sec.len()
    {
        return;
    }

    let phase = PhaseCorrection {
        rate_hz: rate_hz_for_correction.into(),
        delay_samples: delay_samples_for_correction.into(),
        acel_hz: acel_hz_for_correction,
        jerk_hz_per_s2: jerk_hz_per_s2_for_correction,
        snap_hz_per_s3: snap_hz_per_s3_for_correction,
        effective_integration_length: 1.0,
        start_time_offset_sec: 0.0,
        reference_frequency_hz,
    };
    let Some(phases) = build_phase_factors_at_times(
        phase,
        sampling_speed,
        fft_point,
        times_sec.iter().copied(),
        channel_origin_bins,
    ) else {
        return;
    };

    apply_phase_factors_in_place(data, fft_point_half, phases);
}

fn apply_phase_factors_in_place(data: &mut [C32], fft_point_half: usize, phases: Vec<RowPhase>) {
    for (row, mut phase) in data.chunks_mut(fft_point_half).zip(phases) {
        for sample in row.iter_mut() {
            *sample = phase.correct(*sample);
            phase.advance();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plot_fft_rounds_before_padding_without_rescaling_signal() {
        let input = vec![C32::new(1., 0.); 10 * 4];
        let (native, n) = process_fft(&input, 10, 8, 32_000_000, &[], 1);
        assert_eq!(n, 10);
        for factor in [1, 2, 4, 8] {
            let padding = RatePadding::Plot(factor);
            let (plot, m) = process_fft(&input, 10, 8, 32_000_000, &[], padding);
            assert_eq!(m, 16 * factor as usize);
            assert_eq!(padding.fft_len(7800), 8192 * factor as usize);
            assert_eq!(padding.fft_len(8192), 8192 * factor as usize);
            assert_eq!(plot[[1, m / 2]], native[[1, n / 2]]);
        }
    }

    #[test]
    fn fused_phase_correction_fft_matches_pre_corrected_fft() {
        let fft_point = 8;
        let fft_point_half = (fft_point / 2) as usize;
        let rows = 5usize;
        let input: Vec<C32> = (0..rows * fft_point_half)
            .map(|idx| C32::new(idx as f32 * 0.25 + 1.0, idx as f32 * -0.125))
            .collect();
        let mut corrected = input.clone();
        apply_phase_correction_in_place_at_frequency(
            &mut corrected,
            fft_point_half,
            0.03,
            0.2,
            0.001,
            0.0,
            0.0,
            0.5,
            32_000_000,
            fft_point as u32,
            0.25,
            8_400_000_000.0,
        );

        let (expected, expected_padding) =
            process_fft(&corrected, rows as i32, fft_point, 32_000_000, &[], 1);
        let (actual, actual_padding) = process_fft_with_phase_correction_at_frequency(
            &input,
            rows as i32,
            fft_point,
            32_000_000,
            &[],
            1,
            0.03,
            0.2,
            0.001,
            0.0,
            0.0,
            0.5,
            0.25,
            8_400_000_000.0,
        );

        assert_eq!(expected_padding, actual_padding);
        assert_eq!(expected.dim(), actual.dim());
        for (expected, actual) in expected.iter().zip(actual.iter()) {
            assert!((expected.re - actual.re).abs() < 1.0e-4);
            assert!((expected.im - actual.im).abs() < 1.0e-4);
        }
    }

    #[test]
    fn fused_recorded_time_fft_matches_padded_pre_corrected_fft() {
        let fft_point = 16;
        let channels = (fft_point / 2) as usize;
        let sampling_speed = 32_000_000;
        let times_sec = [0.0, 0.5, 1.5, 3.0, 3.5];
        let physical_rows = times_sec.len() as i32;
        let rate_hz = 0.31;
        let delay_samples = 1.7;
        let acel_hz = 0.02;
        let jerk_hz_per_s2 = 0.0003;
        let snap_hz_per_s3 = -0.00001;
        let reference_frequency_hz = 8_400_000_000.0;
        let channel_origin_bins = 0.25;
        let rfi_ranges = [(1, 2), (6, 6)];
        let input: Vec<C32> = (0..7 * channels)
            .map(|index| C32::new(index as f32 * 0.125 - 3.0, index as f32 * -0.25))
            .collect();
        let mut corrected = input.clone();
        apply_phase_correction_in_place_at_times(
            &mut corrected[..times_sec.len() * channels],
            channels,
            rate_hz,
            delay_samples,
            acel_hz,
            jerk_hz_per_s2,
            snap_hz_per_s3,
            sampling_speed as u32,
            fft_point as u32,
            &times_sec,
            reference_frequency_hz,
            channel_origin_bins,
        );

        for rate_padding in [1, 2] {
            let (expected, expected_length) = process_fft(
                &corrected,
                physical_rows,
                fft_point,
                sampling_speed,
                &rfi_ranges,
                rate_padding,
            );
            let (actual, actual_length) = process_fft_with_phase_correction_at_times(
                &input,
                physical_rows,
                fft_point,
                sampling_speed,
                &rfi_ranges,
                rate_padding,
                rate_hz,
                delay_samples,
                acel_hz,
                jerk_hz_per_s2,
                snap_hz_per_s3,
                &times_sec,
                reference_frequency_hz,
                channel_origin_bins,
            );
            assert_eq!(expected_length, actual_length);
            assert_eq!(expected.dim(), actual.dim());
            for (expected, actual) in expected.iter().zip(&actual) {
                assert_eq!(expected.re.to_bits(), actual.re.to_bits());
                assert_eq!(expected.im.to_bits(), actual.im.to_bits());
            }
        }
    }

    #[test]
    fn wideband_taylor_correction_leaves_a_fixed_delay_over_600_seconds() {
        let sampling_speed = 32_000_000u32;
        let reference_frequency_hz = 8_400_000_000.0;
        let fft_point = 64u32;
        let fft_point_half = (fft_point / 2) as usize;
        let rows = 3usize;
        let integration_time = 300.0f32;
        let fixed_delay_samples = 1.25f64;
        let rate_hz = 0.731f32;
        let acel_hz_per_s = 0.0017f32;
        let frequency_step_hz = sampling_speed as f64 / fft_point as f64;
        let fixed_delay_seconds = fixed_delay_samples / sampling_speed as f64;

        // Synthetic visibility follows phi(nu,t)=2*pi*nu*tau(t), with rate
        // and acceleration defined at reference_frequency_hz. After removing
        // those time-dependent terms, only the fixed frequency slope remains.
        let mut visibility = Vec::with_capacity(rows * fft_point_half);
        for row in 0..rows {
            let time_sec = row as f64 * integration_time as f64;
            let temporal_cycles =
                rate_hz as f64 * time_sec + 0.5 * acel_hz_per_s as f64 * time_sec.powi(2);
            for channel in 0..fft_point_half {
                let baseband_frequency_hz = channel as f64 * frequency_step_hz;
                let angle = 2.0
                    * PI
                    * (temporal_cycles
                        + baseband_frequency_hz
                            * (fixed_delay_seconds + temporal_cycles / reference_frequency_hz));
                visibility.push(C32::new(angle.cos() as f32, angle.sin() as f32));
            }
        }

        apply_phase_correction_in_place_at_frequency(
            &mut visibility,
            fft_point_half,
            rate_hz,
            0.0,
            acel_hz_per_s,
            0.0,
            0.0,
            integration_time,
            sampling_speed,
            fft_point,
            0.0,
            reference_frequency_hz,
        );

        for row in visibility.chunks(fft_point_half) {
            for (channel, &actual) in row.iter().enumerate() {
                let baseband_frequency_hz = channel as f64 * frequency_step_hz;
                let angle = 2.0 * PI * baseband_frequency_hz * fixed_delay_seconds;
                let expected = C32::new(angle.cos() as f32, angle.sin() as f32);
                assert!((actual.re - expected.re).abs() < 5.0e-4);
                assert!((actual.im - expected.im).abs() < 5.0e-4);
            }
        }
    }

    #[test]
    fn delay_padding_preserves_integer_delay_samples() {
        let fft_point = 8;
        let rate_bins = 3;
        let mut spectrum = Array2::<C32>::zeros((fft_point / 2, rate_bins));
        for ((row, col), value) in spectrum.indexed_iter_mut() {
            *value = C32::new((row + 2 * col) as f32, (2 * row + col) as f32 * 0.1);
        }

        let unpadded = process_ifft(&spectrum, fft_point as i32, rate_bins);
        let factor = 4usize;
        let padded =
            process_ifft_with_delay_padding(&spectrum, fft_point as i32, rate_bins, factor);

        for rate in 0..rate_bins {
            for delay_idx in 0..fft_point {
                // Axes are [-N/2+1, ..., N/2] and
                // [-N/2+1/f, ..., N/2], respectively.
                let padded_idx = factor * (delay_idx + 1) - 1;
                let expected = unpadded[[rate, delay_idx]];
                let actual = padded[[rate, padded_idx]];
                assert!((expected.re - actual.re).abs() < 1.0e-4);
                assert!((expected.im - actual.im).abs() < 1.0e-4);
            }
        }
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    #[test]
    fn parallel_matches_serial_with_partial_batch_and_extra_rows() {
        let input = Array2::from_shape_fn((256, 259), |(i, j)| C32::new(i as f32, j as f32));
        rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap()
            .install(|| {
                let result = process_ifft_with_delay_padding(&input, 512, 261, 2);
                let mut reference = DelayTransform::new(512, 2);
                for (i, column) in input.columns().into_iter().enumerate() {
                    assert!(reference
                        .delay_bins(column)
                        .eq(result.row(i).iter().copied()));
                }
                assert!(result
                    .slice(s![259.., ..])
                    .iter()
                    .all(|x| *x == C32::default()));
            });
    }

    #[test]
    #[ignore = "requires local cor/ observations"]
    fn compare_observed_planes() {
        use crate::read::{read_cor_file_with_options, CorReadOptions};
        use std::time::Instant;
        let mut count = 0;
        let mut elapsed = [std::time::Duration::ZERO; 2];
        for entry in std::fs::read_dir("cor").unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() || path.extension().is_none_or(|x| x != "cor") {
                continue;
            }
            let data = read_cor_file_with_options(
                &path,
                &CorReadOptions {
                    length: Some(256),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{} {e}", path.display()));
            let n = data.header.fft_point;
            let (input, rows) = process_fft(
                &data.visibility,
                data.sectors_read,
                n,
                data.header.sampling_speed,
                &[],
                2,
            );
            let mut reference = DelayTransform::new(n as usize, 1);
            let start = Instant::now();
            let mut expected = Vec::with_capacity(rows * n as usize);
            for col in input.columns() {
                expected.extend(reference.delay_bins(col));
            }
            elapsed[0] += start.elapsed();
            let start = Instant::now();
            let actual = process_ifft(&input, n, rows);
            elapsed[1] += start.elapsed();
            assert!(actual.iter().copied().eq(expected), "{}", path.display());
            count += 1;
        }
        assert!(count > 0);
        eprintln!("{count} files, serial vs adaptive {elapsed:?}");
    }
}

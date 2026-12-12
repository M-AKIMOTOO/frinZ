//! Local, phase-preserving single-point measurements. No FFT peak search.
//! .cor uses the positive geometric phase convention. See docs/point-measurements.md.
use crate::args::Args;
use crate::bandpass::{bandpass_gains, read_bandpass_file};
use crate::frmap::{project_baseline, MapSampling};
use crate::header::{parse_header, validate_cor_payload, CorHeader};
use crate::input_support::{open_input_data, open_sky_data, output_stem_from_path};
use crate::read::{read_sector_metadata, read_visibility_data};
use crate::rfi::{flagged_channels, has_histogram_mode, parse_rfi_ranges};
use crate::utils::greenwich_sidereal_angle;
use chrono::{DateTime, Duration, Utc};
use nalgebra::{Matrix2, Vector2};
use num_complex::Complex64;
use rayon::prelude::*;
use serde_json::json;
use std::error::Error;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::fs;
use std::io::{Cursor, Write};
use std::path::Path;

const MAS: f64 = TAU / 1_296_000_000.0;
const C: f64 = 299_792_458.0;
type Offset = Vector2<f64>;
type ResultBox<T> = Result<T, Box<dyn Error>>;

// For each channel maximize Re(T R* exp(-i phi)). With a known, high-S/N
// reference this profiles out the common real amplitude by least squares.
// In rate mode T and R are disjoint time-lag products, the fit is in power.
struct Sample {
    hz: f64,
    cross: Complex64,
    weight: f64,
}

struct Epoch {
    uvw: [f64; 3], // metres or difference in metres
    samples: Vec<Sample>,
}

#[derive(Default)]
struct Block {
    epochs: Vec<Epoch>,
    start: Option<DateTime<Utc>>,
    end: Option<DateTime<Utc>>,
    target_power: f64,
}

#[derive(Clone, Copy, Debug)]
struct Fit {
    offset: Offset,
    scale: f64,
    condition: f64,
    coherence: f64,
}

impl Fit {
    fn parameters(self, rate: bool) -> [f64; 3] {
        [
            self.offset.x / MAS,
            self.offset.y / MAS,
            if rate { self.scale.sqrt() } else { self.scale },
        ]
    }
}

pub(crate) fn n_minus_one(l: f64, m: f64) -> f64 {
    let r2 = l * l + m * m;
    -r2 / (1.0 + (1.0 - r2).sqrt())
}

fn fit(blocks: &[Block], omit: Option<usize>, seed: Offset) -> Result<Fit, &'static str> {
    let active = || {
        blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (Some(i) != omit).then_some(b))
    };
    let norm = active().map(|b| b.target_power).sum::<f64>();
    let weight = active()
        .flat_map(|b| &b.epochs)
        .flat_map(|e| &e.samples)
        .map(|s| s.weight)
        .sum::<f64>();
    if !norm.is_finite() || norm <= 0. || !weight.is_finite() || weight <= 0. {
        return Err("No finite signal or reference power");
    }
    let mut x = seed;
    let nz0 = n_minus_one(seed.x, seed.y);
    for _ in 0..30 {
        let nz = n_minus_one(x.x, x.y);
        let n = nz + 1.;
        if !n.is_finite() || n <= 0. {
            return Err("Point outside the tangent hemisphere");
        }
        let mut score = 0.;
        let mut grad = Offset::zeros();
        let mut curvature = Matrix2::zeros();
        let mut design = Matrix2::zeros();
        let mut phase_change: f64 = 0.;
        let h = (Matrix2::identity() + x * x.transpose() / n.powi(2)) / n;
        for epoch in active().flat_map(|b| &b.epochs) {
            let [u, v, w] = epoch.uvw;
            let plane = Offset::new(u, v);
            let phase = (TAU / C) * (plane.dot(&x) + w * nz);
            let displacement = (TAU / C) * (plane.dot(&(x - seed)) + w * (nz - nz0));
            let d = (plane - x * (w / n)) * (TAU / C);
            let dd = d * d.transpose();
            let (mut first, mut second, mut sum_w) = (0., 0., 0.);
            for s in &epoch.samples {
                phase_change = phase_change.max((s.hz * displacement).abs());
                let (sn, cs) = (s.hz * phase).sin_cos();
                let re = s.cross.re * cs + s.cross.im * sn;
                let im = s.cross.im * cs - s.cross.re * sn;
                score += re;
                first += im * s.hz;
                second += re * s.hz * s.hz;
                sum_w += s.weight * s.hz * s.hz;
            }
            grad += d * first;
            curvature += dd * second + h * (first * w * TAU / C);
            design += dd * sum_w;
        }
        if phase_change > FRAC_PI_2 {
            return Err("Fit moved more than a quarter cycle from the supplied position");
        }
        if score <= 0. || !score.is_finite() {
            return Err("Non-positive coherent signal at the trial position");
        }
        // The singular-value ratio of the two projected phase gradients
        // detects one-dimensional tracks even when noise creates curvature.
        let largest =
            0.5 * (design.trace() + (design[(0, 0)] - design[(1, 1)]).hypot(2. * design[(0, 1)]));
        let condition = largest / design.determinant().sqrt();
        if !condition.is_finite() || condition > 1_000. {
            return Err("Insufficient independent east/north coverage (condition > 1000)");
        }
        let step = curvature
            .cholesky()
            .ok_or("Trial point is not in a concave peak")?
            .solve(&grad);
        let scale = score / weight;
        if !step.norm().is_finite() {
            return Err("Non-finite position update");
        }
        if step.norm() < 1.0e-7 * MAS {
            return Ok(Fit {
                offset: x,
                scale,
                condition,
                coherence: score / (norm * weight).sqrt(),
            });
        }
        x += step;
    }
    Err("Point-source fit did not converge")
}

struct Estimate {
    solution: Fit,
    replicates: Vec<Fit>,
    covariance: [[f64; 3]; 3],
    scale_se: f64,
}

fn estimate(blocks: &[Block], seed: Offset, rate: bool) -> Result<Estimate, String> {
    if blocks.len() < 4 || blocks.iter().any(|block| block.epochs.is_empty()) {
        return Err("Need at least four populated time blocks. Reduce --point-blocks or lag, or increase the time span.".into());
    }
    let solution = fit(blocks, None, seed)?;
    let replicates = (0..blocks.len())
        .into_par_iter()
        .map(|i| {
            fit(blocks, Some(i), seed)
                .map_err(|e| format!("Jackknife excluding block {} failed. {e}", i + 1))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = blocks.len() as f64;
    let factor = (count - 1.) / count;
    let mean_scale = replicates.iter().map(|f| f.scale).sum::<f64>() / count;
    let scale_se = (factor
        * replicates
            .iter()
            .map(|f| (f.scale - mean_scale).powi(2))
            .sum::<f64>())
    .sqrt();
    let samples: Vec<_> = replicates.iter().map(|f| f.parameters(rate)).collect();
    let covariance = jackknife_covariance(&samples);
    if !scale_se.is_finite()
        || scale_se <= f64::EPSILON * solution.scale
        || covariance.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("No measurable block scatter. Cannot estimate statistical uncertainty.".into());
    }
    Ok(Estimate {
        solution,
        replicates,
        covariance,
        scale_se,
    })
}

fn jackknife_covariance(samples: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let count = samples.len() as f64;
    let factor = (count - 1.) / count;
    let mean: [f64; 3] = std::array::from_fn(|i| samples.iter().map(|s| s[i]).sum::<f64>() / count);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            factor
                * samples
                    .iter()
                    .map(|s| (s[i] - mean[i]) * (s[j] - mean[j]))
                    .sum::<f64>()
        })
    })
}

// Rotate the fitted unit vector from the target tangent basis into the
// reference basis. Group small differences to retain sub-mas precision.
fn reference_offsets(x: Offset, target: &CorHeader, reference: &CorHeader) -> Offset {
    let da = target.source_position_ra - reference.source_position_ra;
    let (sa, ca) = da.sin_cos();
    let (sd, cd) = target.source_position_dec.sin_cos();
    let (s, c) = (target.source_position_dec - reference.source_position_dec).sin_cos();
    let n = 1. + n_minus_one(x.x, x.y);
    let r = n * cd - x.y * sd;
    let east = r * sa + x.x * ca;
    let north = n * s
        + x.y * c
        + reference.source_position_dec.sin() * (2. * r * (0.5 * da).sin().powi(2) + x.x * sa);
    Offset::new(east, north)
}

// Maximum geometric phase spans across one native channel and one exposure.
// These diagnose potential averaging loss. No primary beam or smearing
// correction is inferred from an uncalibrated baseline.
fn phase_spans(h: &CorHeader, sampling: &MapSampling, max_hz: f64, x: Offset) -> [f64; 2] {
    let projection = project_baseline(h);
    let nz = n_minus_one(x.x, x.y);
    let delay = |t| {
        let (u, v, w, _, _) = projection.project(greenwich_sidereal_angle(t));
        (u * x.x + v * x.y + w * nz) / C
    };
    let half = Duration::nanoseconds((f64::from(sampling.cadence_s) * 5e8).round() as i64);
    let width = f64::from(h.sampling_speed) / f64::from(h.fft_point);
    let mut result = [0.0_f64; 2];
    for t in sampling
        .runs
        .iter()
        .flat_map(|run| &sampling.epochs[run.clone()])
    {
        result[0] = result[0].max(width * delay(*t + half).abs());
        result[1] = result[1].max(max_hz * (delay(*t + half + half) - delay(*t)).abs());
    }
    result
}

fn validate_sky_header(h: &CorHeader) -> ResultBox<()> {
    if !h.source_position_ra.is_finite()
        || !h.source_position_dec.is_finite()
        || h.source_position_dec.abs() > FRAC_PI_2
        || h.station1_position
            .iter()
            .chain(&h.station2_position)
            .any(|x| !x.is_finite())
    {
        return Err("Invalid phase centre or station coordinates".into());
    }
    Ok(())
}

fn check_reference(a: &CorHeader, b: &CorHeader) -> ResultBox<()> {
    if a.station1_position != b.station1_position
        || a.station2_position != b.station2_position
        || a.station1_name != b.station1_name
        || a.station2_name != b.station2_name
        || a.fft_point != b.fft_point
        || a.observing_frequency != b.observing_frequency
        || a.sampling_speed != b.sampling_speed
    {
        return Err(
            "Reference must have the same ordered baseline and native frequency grid".into(),
        );
    }
    if a.source_position_ra == b.source_position_ra
        && a.source_position_dec == b.source_position_dec
    {
        return Err(
            "In-beam reference and target must have distinct correlation phase centres".into(),
        );
    }
    Ok(())
}

fn channels(args: &Args, header: &CorHeader) -> ResultBox<Vec<(usize, f64, Complex64)>> {
    if has_histogram_mode(&args.rfi) || args.rfi_npz_mask.is_some() {
        return Err("Point fits accept native frequency ranges for --rfi. Rate-plane masks cannot be applied to native phases.".into());
    }
    let count = header.fft_point as usize / 2;
    let width = f64::from(header.sampling_speed) / f64::from(header.fft_point);
    let ranges = parse_rfi_ranges(&args.rfi, (width * 1.0e-6) as f32)?;
    let flags = flagged_channels(count, &ranges);
    let bp = args
        .bandpass
        .as_deref()
        .map(read_bandpass_file)
        .transpose()?;
    if bp.as_ref().is_some_and(|b| b.len() != count) {
        return Err("Point fitting requires a native-channel bandpass".into());
    }
    let gains = bp.as_deref().map(|b| bandpass_gains(b).collect::<Vec<_>>());
    let mut result = Vec::new();
    for (i, &flag) in flags.iter().enumerate().skip(1) {
        if flag || args.point_channel.is_some_and(|ch| ch != i) {
            continue;
        }
        if bp.as_ref().is_some_and(|b| b[i].norm_sqr() <= 1.0e-18) {
            continue;
        }
        let gain = gains.as_ref().map_or(Complex64::new(1., 0.), |g| g[i]);
        let hz = header.observing_frequency + i as f64 * width;
        if !gain.norm_sqr().is_finite() || gain.norm_sqr() == 0. || !hz.is_finite() || hz <= 0. {
            return Err("Invalid channel gain or frequency".into());
        }
        result.push((i, hz, gain));
    }
    if result.is_empty() {
        return Err("No usable non-DC channel (check --point-channel and --rfi)".into());
    }
    Ok(result)
}

fn lag_from_args(args: &Args) -> ResultBox<usize> {
    if args.imaging.as_ref().is_some_and(|v| !v.is_empty()) {
        return Err(
            "Use --imaging without image-generation tokens for a native visibility point fit"
                .into(),
        );
    }
    let Some(opts) = &args.fringe_rate_map else {
        return Ok(0);
    };
    match opts.as_slice() {
        [] => Ok(1),
        [opt] if opt.starts_with("lag:") => {
            let lag = opt[4..].parse::<usize>()?;
            if lag == 0 || lag > i32::MAX as usize {
                return Err("Invalid --frmap lag in sectors".into());
            }
            Ok(lag)
        }
        _ => Err(
            "For point measurements use --frmap [lag:N] and optionally --point-channel CH".into(),
        ),
    }
}

pub fn run(
    args: &Args,
    time_flags: &[(DateTime<Utc>, DateTime<Utc>)],
    pp_flags: &[(u32, u32)],
) -> ResultBox<()> {
    args.validate_runtime()?;
    let [l, m] = args.measure_point.as_slice() else {
        return Err("Expected --measure-point L M".into());
    };
    let seed = Offset::new(*l, *m) * MAS;
    let lag = lag_from_args(args)?;
    let rate = lag > 0;
    let mode = if rate {
        "frmap"
    } else if args.in_beam {
        "inbeamVLBI"
    } else {
        "imaging"
    };
    let input = args.input.as_deref().ok_or("Missing --input")?;
    let data = open_sky_data(input, args)?;
    let mut target = Cursor::new(data.as_slice());
    let header = parse_header(&mut target)?;
    validate_cor_payload(&header, data.as_slice().len())?;
    validate_sky_header(&header)?;
    if header.station1_position == header.station2_position {
        return Err("An autocorrelation cannot constrain a sky position".into());
    }
    let ref_data = args
        .reference_cor
        .as_deref()
        .map(open_input_data)
        .transpose()?;
    let mut reference = ref_data.as_ref().map(|d| Cursor::new(d.as_slice()));
    let ref_header = if let Some(r) = &mut reference {
        let h = parse_header(r)?;
        validate_cor_payload(&h, r.get_ref().len())?;
        validate_sky_header(&h)?;
        check_reference(&header, &h)?;
        Some(h)
    } else {
        None
    };
    let channels = channels(args, &header)?;
    let count = header.fft_point as usize / 2;
    let sampling = MapSampling::read(data.as_slice(), &header, args, time_flags, pp_flags, None)?;
    if sampling.epochs.windows(2).any(|t| t[1] <= t[0]) {
        return Err("Point measurements require strictly increasing sector timestamps".into());
    }
    let rows: usize = sampling.runs.iter().map(|r| r.len()).sum();
    if rows < args.point_blocks * (2 * lag).max(1) {
        return Err("Too few unflagged sectors for the chosen lag and block count".into());
    }
    let projection = project_baseline(&header);
    let half = Duration::nanoseconds((f64::from(sampling.cadence_s) * 5e8).round() as i64);
    let uvw = |row: usize| {
        let (u, v, w, _, _) =
            projection.project(greenwich_sidereal_angle(sampling.epochs[row] + half));
        [u, v, w]
    };
    // Keep whole pairs inside a single block. Never pair across flags, gaps or scans.
    let mut blocks: Vec<Block> = (0..args.point_blocks).map(|_| Block::default()).collect();
    let mut used = 0;
    let mut skipped = 0;
    let mut ref_diff = 0.;
    let mut ref_power = 0.;
    for run in &sampling.runs {
        let mut first = run.start;
        while first < run.end {
            let ib = used * blocks.len() / rows;
            let stop = ((ib + 1) * rows).div_ceil(blocks.len());
            let last = run.end.min(first + stop - used);
            let block = &mut blocks[ib];
            let window = first..last;
            let nrows = window.len();
            let start = (sampling.first_sector + first) as i32;
            for i in 0..nrows {
                let timing = read_sector_metadata(&mut target, &header, start + i as i32)?;
                if timing.1 != sampling.cadence_s {
                    return Err("A constant integration time is required within the data".into());
                }
                if let (Some(r), Some(h)) = (&mut reference, &ref_header) {
                    if read_sector_metadata(r, h, start + i as i32)? != timing {
                        return Err(format!(
                            "Reference epoch or integration differs at sector {}",
                            start + i as i32
                        )
                        .into());
                    }
                }
            }
            let samples = sampling.read_visibility(&mut target, &header, args, &window)?;
            let refs = if let (Some(r), Some(h)) = (&mut reference, &ref_header) {
                Some(read_visibility_data(r, h, nrows as i32, start, 0, false, &[])?.0)
            } else {
                None
            };
            let unit = Complex64::new(1., 0.);
            let promote =
                |z: num_complex::Complex32| Complex64::new(f64::from(z.re), f64::from(z.im));
            let chunk = (2 * lag).max(1);
            for k in 0..nrows {
                if rate && (k % chunk >= lag || k + lag >= nrows) {
                    continue;
                }
                let a = uvw(first + k);
                let b = uvw(first + k + lag);
                let mut epoch = Epoch {
                    uvw: if rate {
                        std::array::from_fn(|i| b[i] - a[i])
                    } else {
                        a
                    },
                    samples: Vec::with_capacity(channels.len()),
                };
                for &(ch, hz, g) in &channels {
                    let idx = k * count + ch;
                    let product = |v: &[num_complex::Complex32]| {
                        let z = promote(v[idx]) * g;
                        if rate {
                            promote(v[idx + lag * count]) * g * z.conj()
                        } else {
                            z
                        }
                    };
                    let t = product(&samples);
                    let r = refs.as_deref().map_or(unit, product);
                    // Missing or non-finite cells are zero-filled by read_visibility_data.
                    if t.norm_sqr() == 0. || r.norm_sqr() == 0. {
                        skipped += 1;
                        continue;
                    }
                    if let Some(v) = &refs {
                        let other = if rate { k + lag } else { k + 1 };
                        if other < nrows {
                            let x = (promote(v[idx]) * g).norm();
                            let y = (promote(v[other * count + ch]) * g).norm();
                            if y > 0. {
                                ref_diff += (x - y).powi(2);
                                ref_power += x * x + y * y;
                            }
                        }
                    }
                    block.target_power += t.norm_sqr();
                    epoch.samples.push(Sample {
                        hz,
                        cross: t * r.conj(),
                        weight: r.norm_sqr(),
                    });
                }
                if !epoch.samples.is_empty() {
                    block.start.get_or_insert(sampling.epochs[first + k]);
                    block.end = Some(sampling.epochs[first + k + lag] + half + half);
                    block.epochs.push(epoch);
                }
            }
            used += nrows;
            first = last;
        }
    }
    // A conservative diagnostic for a noisy or unstable reference. The
    // ratio estimator assumes negligible noise in the independent variable.
    let ref_scatter = (ref_power > 0.).then(|| (ref_diff / ref_power).sqrt());
    if reference.is_some() && ref_scatter.is_none_or(|s| s > 0.1) {
        return Err("No stable, high-S/N reference: relative amplitude difference scatter exceeds 0.1 or cannot be measured".into());
    }
    let est = if args.cpu > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.cpu as usize)
            .build()?
            .install(|| estimate(&blocks, seed, rate))?
    } else {
        estimate(&blocks, seed, rate)?
    };
    let statistic = est.solution.scale / est.scale_se;
    if statistic < 5. {
        return Err(format!(
            "Insufficient coherent {} for a position (block statistic {statistic:.2} < 5)",
            if rate { "lag power" } else { "amplitude" }
        )
        .into());
    }
    let p = est.solution.parameters(rate);
    let cov = est.covariance;
    let se: [f64; 3] = std::array::from_fn(|i| cov[i][i].sqrt());
    let amp_unit = if reference.is_some() {
        "target/reference"
    } else {
        "input_visibility"
    };
    let spans = phase_spans(
        &header,
        &sampling,
        channels.last().unwrap().1,
        est.solution.offset,
    );
    if spans[0].max(spans[1]) > 0.1 {
        eprintln!("Warning: native channel/exposure phase span exceeds 0.1 cycle. Amplitude may be attenuated by averaging.");
    }
    let relative = ref_header.as_ref().map(|r| {
        let project = |f: Fit| {
            let x = reference_offsets(f.offset, &header,r)/MAS;
            [x.x,x.y,f.parameters(rate)[2]]
        };
        let values:Vec<_> = est.replicates.iter().copied().map(project).collect();
        let covariance = jackknife_covariance(&values);
        let offsets = project(est.solution);
        let errors: [f64; 3] = std::array::from_fn(|i| covariance[i][i].sqrt());
        println!("Target relative to reference centre, east = {:.9e} +/- {:.5e} mas, north = {:.9e} +/- {:.5e} mas",offsets[0],errors[0],offsets[1],errors[1]);
        json!({"estimate":offsets,"standard_error":errors,"jackknife_covariance":covariance})
    });
    let reports: Vec<_> = blocks.iter().zip(&est.replicates).map(|(b, f)| json!({
        "start_utc":b.start.unwrap().to_rfc3339(), "end_utc_exclusive":b.end.unwrap().to_rfc3339(),
        "epochs_or_pairs":b.epochs.len(),
        "samples":b.epochs.iter().map(|e|e.samples.len()).sum::<usize>(),
        "estimate_excluding_block":f.parameters(rate)
    })).collect();
    let source = |h: &CorHeader| json!({"name":h.source_name, "ra_rad":h.source_position_ra,"dec_rad":h.source_position_dec});
    let result = json!({
        "product":"frinZ_local_point", "version":1, "frinz_version":env!("CARGO_PKG_VERSION"),
        "mode":mode, "target_cor":input, "reference_cor":args.reference_cor,
        "phase_centre":source(&header), "reference_phase_centre":ref_header.as_ref().map(source),
        "baseline":[header.station1_name,header.station2_name],
        "station_xyz_m":[header.station1_position,header.station2_position],
        "initial_l_m_mas":args.measure_point, "cadence_s":sampling.cadence_s,
        "length_sectors":args.length,"loop_count":args.loop_, "lag_sectors":lag, "first_sector":args.skip, "selected_sectors":sampling.epochs.len(),
        "unflagged_sectors":rows, "excluded_zero_or_invalid_cells":skipped,
        "frequency_hz":channels.iter().map(|&(_,hz,_)|hz).collect::<Vec<_>>(),
        "channels":channels.iter().map(|&(ch,_,_)|ch).collect::<Vec<_>>(),
        "corrections":{"bandpass":args.bandpass,"contamination_subtract":args.contamination_subtract,
            "flags":args.flagging,"rfi":args.rfi,"delay_sample":args.delay_correct,
            "rate_hz":args.rate_correct,"acceleration_hz_s":args.acel_correct,
            "jerk_hz_s2":args.jerk_correct,"snap_hz_s3":args.snap_correct},
        "relative_to_reference":relative,
        "max_geometric_cycles_per_channel":spans[0],"max_geometric_cycles_per_exposure":spans[1],
        "parameters":["l_mas","m_mas","amplitude"], "amplitude_unit":amp_unit, "estimate":p,
        "standard_error":se,"jackknife_covariance":cov, "blocks":reports,
        "design_condition_number":est.solution.condition, "normalized_coherence":est.solution.coherence,
        "reference_amplitude_difference_scatter":ref_scatter,
        "block_statistic":statistic, "statistic_quantity":if rate {"lag_power"} else {"amplitude"},
        "assumptions":"Local single stationary point. Offsets relative to target phase centre. UTC approximates UT1. Block scatter excludes systematic errors. No primary beam or absolute flux calibration. A reference must be an independent high-S/N on-axis point."
    });
    let dir = input
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join("frinZ")
        .join(mode);
    fs::create_dir_all(&dir)?;
    let tag = args
        .point_channel
        .map_or_else(String::new, |ch| format!("_ch{ch}"));
    let mut stem = format!("{}_point{tag}", output_stem_from_path(input)?);
    if rate {
        stem.push_str(&format!("_lag{lag}"));
    }
    if reference.is_some() {
        stem.push_str("_ref");
    }
    if args.bandpass.is_some() {
        stem.push_str("_bp");
    }
    if !args.rfi.is_empty() {
        stem.push_str("_rfi");
    }
    if args.contamination_subtract.is_some() {
        stem.push_str("_contamisubt");
    }
    let path = dir.join(format!("{stem}.json"));
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer_pretty(&mut tmp, &result)?;
    writeln!(tmp)?;
    tmp.persist(&path)?;
    println!(
        "Local point relative to target phase centre (block jackknife, statistical errors only)"
    );
    println!(
        "l = {:.8e} +/- {:.5e} mas, m = {:.8e} +/- {:.5e} mas",
        p[0], se[0], p[1], se[1]
    );
    println!("Amplitude = {:.8e} +/- {:.5e} ({amp_unit})", p[2], se[2]);
    println!("Measurement saved to {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(uvw: [f64; 3], pos: Offset, ratio: f64, ref_amp: f64) -> Block {
        let n = (1. - pos.norm_squared()).sqrt();
        let angle = TAU * 8.4e9 / C * (uvw[0] * pos.x + uvw[1] * pos.y + uvw[2] * (n - 1.));
        let weight = ref_amp.powi(2);
        Block {
            epochs: vec![Epoch {
                uvw,
                samples: vec![Sample {
                    hz: 8.4e9,
                    weight,
                    cross: Complex64::from_polar(ratio * weight, angle),
                }],
            }],
            target_power: ratio.powi(2) * weight,
            ..Block::default()
        }
    }

    #[test]
    fn local_phase_model_recovers_signed_offsets_and_power_ratio() {
        let truth = Offset::new(-0.001, 0.002);
        let blocks: Vec<_> = (0..16)
            .map(|i| {
                let (s, c) = (i as f64 * TAU / 16.).sin_cos();
                block([8e5 * c, 4e5 * s, 2e6], truth, 0.16, 1. + 0.1 * s)
            })
            .collect();
        let solution = fit(&blocks, None, truth + Offset::new(0.44, -0.26) * MAS).unwrap();
        assert!((solution.offset - truth).norm() / MAS < 1e-5);
        assert!((solution.parameters(true)[2] - 0.4).abs() < 1e-10);
        assert!((solution.parameters(false)[2] - 0.16).abs() < 1e-10);
    }

    #[test]
    fn refuse_rank_deficiency_even_if_only_in_a_jackknife_replicate() {
        let origin = Offset::zeros();
        let mut blocks: Vec<_> = (0..6)
            .map(|i| block([1e6, 0., 0.], origin, 1. + 0.01 * i as f64, 1.))
            .collect();
        assert!(fit(&blocks, None, origin).is_err());
        blocks.push(block([0., 1e6, 0.], origin, 1., 1.));
        assert!(fit(&blocks, None, origin).is_ok());
        assert!(estimate(&blocks, origin, false)
            .err()
            .unwrap()
            .contains("excluding block 7"));
    }

    #[test]
    fn jackknife_uses_replicate_mean_and_retains_covariances() {
        let samples = [[1., 3., 0.], [2., 2., 1.], [3., 1., 0.], [4., 0., 1.]];
        let cov = jackknife_covariance(&samples);
        assert_eq!(cov[0][0], 3.75);
        assert_eq!(cov[0][1], -3.75);
        assert_eq!(cov[2][1], -0.75);
        assert_eq!(cov[2][2], 0.75);
    }

    #[test]
    fn transform_wraps_ra_and_includes_declination_projection() {
        let dec = std::f64::consts::FRAC_PI_3;
        let a = CorHeader {
            source_position_ra: 2. * MAS,
            source_position_dec: dec,
            ..CorHeader::default()
        };
        let b = CorHeader {
            source_position_ra: TAU - 2. * MAS,
            source_position_dec: dec + MAS,
            ..CorHeader::default()
        };
        let lm = reference_offsets(Offset::zeros(), &a, &b) / MAS;
        assert!((lm.x - 2.).abs() < 1e-6);
        assert!((lm.y + 1.).abs() < 1e-6);
    }
}

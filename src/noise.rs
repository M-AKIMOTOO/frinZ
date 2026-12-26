//! Noise statistics on the native [rate, delay] plane. Amplitudes are fractions.
use crate::analysis::AnalysisResults;
use crate::args::Args;
use crate::header::CorHeader;
use crate::npy_output::{make_npy, NamedNpz, NpyMeta};
use crate::utils::{delay_rate_mask_bounds, in_delay_rate_mask, widen};
use chrono::{DateTime, Utc};
use ndarray::Array2;
use num_complex::{Complex32, Complex64};
use plotters::prelude::*;
use std::f64::consts::{LN_2, PI};
use std::io::{self, BufWriter, Write};
use std::path::Path;

const BLOCK: usize = 32;
const BINS: usize = 128;
const SETS: [&str; 3] = ["all", "off", "clean"];

fn median(x: &mut [f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let n = x.len();
    let (lower, mid, _) = x.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *mid
    } else {
        mid.midpoint(lower.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }
}

fn mad_sigma(x: &mut [f64]) -> f64 {
    let center = median(x);
    for v in &mut *x {
        *v = (*v - center).abs();
    }
    median(x) * 1.482602218505602
}

// One reusable f64 workspace for order statistics. Use centered sums for
// variances, even on a plane containing a strong coherent component.
fn statistics(
    samples: impl Iterator<Item = Complex64> + Clone,
    tmp: &mut Vec<f64>,
) -> Vec<(&'static str, f64)> {
    tmp.clear();
    let mut sum = Complex64::default();
    let (mut amp, mut power) = (0., 0.);
    for z in samples.clone() {
        sum += z;
        let r = z.norm_sqr().sqrt();
        amp += r;
        power += z.norm_sqr();
        tmp.push(r);
    }
    let n = tmp.len() as f64;
    let mean = sum / n;
    let avg = amp / n;
    let med = median(tmp);
    let denom = if n > 1. { n - 1. } else { f64::NAN };
    let (mut xx, mut yy, mut xy, mut distance) = (0., 0., 0., 0.);
    let (mut m2, mut m3, mut m4) = (0., 0., 0.);
    for z in samples.clone() {
        let v = z - mean;
        xx += v.re * v.re;
        yy += v.im * v.im;
        xy += v.re * v.im;
        distance += v.norm_sqr().sqrt();
        let delta = z.norm_sqr().sqrt() - avg;
        let square = delta * delta;
        m2 += square;
        m3 += square * delta;
        m4 += square * square;
    }
    tmp.clear();
    tmp.extend(samples.clone().map(|z| z.re));
    let mad_re = mad_sigma(tmp);
    tmp.clear();
    tmp.extend(samples.map(|z| z.im));
    let mad_im = mad_sigma(tmp);
    vec![
        ("n_used", n),
        ("mean_re", mean.re),
        ("mean_im", mean.im),
        ("var_re", xx / denom),
        ("var_im", yy / denom),
        ("std_re", (xx / denom).sqrt()),
        ("std_im", (yy / denom).sqrt()),
        ("corr_re_im", xy / (xx * yy).sqrt()),
        ("amp_mean", avg),
        ("amp_median", med),
        ("amp_rms", (power / n).sqrt()),
        ("amp_var", m2 / denom),
        ("amp_std", (m2 / denom).sqrt()),
        ("amp_skew", m3 * n.sqrt() / m2.powf(1.5)),
        ("amp_excess", m4 * n / (m2 * m2) - 3.),
        ("sigma_iq", ((xx + yy) / (2. * denom)).sqrt()),
        ("sigma_mle", (power / (2. * n)).sqrt()),
        ("sigma_mean", avg * (2. / PI).sqrt()),
        ("sigma_median", med / (2. * LN_2).sqrt()),
        ("sigma_mad_re", mad_re),
        ("sigma_mad_im", mad_im),
        ("mean_abs_dev", distance / n),
    ]
}

// The two outside bins retain both tails. All three populations share edges.
struct Histogram {
    edges: Vec<f64>,
    counts: [Vec<u64>; 3],
}
impl Histogram {
    fn new(lo: f64, hi: f64) -> Self {
        let mut edges = vec![f64::NEG_INFINITY];
        edges.extend((0..=BINS).map(|i| lo + (hi - lo) * i as f64 / BINS as f64));
        edges.push(f64::INFINITY);
        Self {
            edges,
            counts: std::array::from_fn(|_| vec![0; BINS + 2]),
        }
    }
    fn add(&mut self, x: f64, class: u8) {
        let i = self.edges.partition_point(|&edge| edge <= x) - 1;
        for row in &mut self.counts[..class as usize] {
            row[i] += 1;
        }
    }
    fn save(&self, npz: &mut NamedNpz, name: &str) -> io::Result<()> {
        npz.add_f64_1d(&format!("{name}_edges"), &self.edges);
        npz.add_array(
            &format!("{name}_counts"),
            "<u8",
            &[3, BINS + 2],
            self.counts.iter().flatten().map(|v| v.to_le_bytes()),
        )
    }
}

fn plot_distributions(
    path: &Path,
    title: &str,
    scale: f64,
    histograms: [&Histogram; 5],
) -> Result<(), Box<dyn std::error::Error>> {
    let blue = RGBColor(16, 101, 160);
    let red = RGBColor(203, 66, 30);
    let gray = RGBColor(139, 147, 156);
    let green = RGBColor(0, 133, 79);
    let [amp, power, re, im, phase] = histograms;
    let plots = [
        ("amp", amp, "Amplitude / sigma", 0., 8.),
        ("amp_tail", amp, "Amplitude tail / sigma", 0., 8.),
        ("power", power, "Power / sigma^2", 0., 24.),
        ("re", re, "Real / sigma", -6., 6.),
        ("im", im, "Imaginary / sigma", -6., 6.),
        ("phase", phase, "Phase (rad)", -PI, PI),
    ];
    for (i, (suffix, hist, label, lo, hi)) in plots.into_iter().enumerate() {
        let mut name = path.file_stem().unwrap().to_os_string();
        name.push(format!("_{suffix}.png"));
        let output = path.with_file_name(name);
        let root = BitMapBackend::new(&output, (1600, 1000)).into_drawing_area();
        root.fill(&WHITE)?;
        let heading = format!("{title}     sigma = {scale:.5e}");
        let body = root.titled(&heading, ("sans-serif", 32))?;
        let (key, area) = body.split_vertically(68);
        for (x, color, text) in [
            (65, gray, "All cells"),
            (345, blue, "Excluding fringe axes"),
            (850, green, "5-sigma clipped"),
            (1260, red, "Ideal noise"),
        ] {
            let line = [(x, 29), (x + 72, 29)];
            if color == blue {
                for start in [0, 28, 56] {
                    key.draw(&PathElement::new(
                        [(x + start, 29), (x + start + 16, 29)],
                        blue.stroke_width(5),
                    ))?;
                }
            } else if color == green {
                for start in [0, 24, 48, 72] {
                    key.draw(&Circle::new((x + start, 29), 5, green.filled()))?;
                }
            } else {
                key.draw(&PathElement::new(
                    line,
                    color.stroke_width(if color == gray { 7 } else { 3 }),
                ))?;
            }
            key.draw(&Text::new(
                text,
                (x + 90, 14),
                ("sans-serif", 32).into_font().color(&color),
            ))?;
        }
        let dx = (hi - lo) / BINS as f64;
        // Shared bin edges and scale, but each population has its own denominator.
        let data = hist.counts.each_ref().map(|counts| {
            let total = counts.iter().sum::<u64>() as f64;
            let mut remaining = total - counts[0] as f64;
            let mut points = Vec::with_capacity(BINS);
            if total > 0. {
                for (j, &n) in counts[1..=BINS].iter().enumerate() {
                    let edge = lo + j as f64 * dx;
                    if i == 1 {
                        // Include overflow, and omit log10(0) beyond the last observation.
                        if remaining == 0. {
                            break;
                        }
                        points.push((edge, (remaining / total).log10()));
                        remaining -= n as f64;
                    } else {
                        points.push((edge + dx / 2., n as f64 / (total * dx)));
                    }
                }
            }
            points
        });
        let mut model = Vec::new();
        for j in 0..BINS {
            let edge = lo + j as f64 * dx;
            if i == 1 {
                model.push((edge, -0.5 * edge * edge * std::f64::consts::LOG10_E));
            } else {
                let x = edge + dx / 2.;
                let density = match i {
                    0 => x * (-0.5 * x * x).exp(),
                    2 => 0.5 * (-0.5 * x).exp(),
                    3 | 4 => (-0.5 * x * x).exp() / (2. * PI).sqrt(),
                    _ => 1. / (2. * PI),
                };
                model.push((x, density));
            }
        }
        let (range, ylabel) = if i == 1 {
            (-14.0..0.0, "log10 P(R >= x sigma)")
        } else {
            let max = data
                .iter()
                .flatten()
                .chain(&model)
                .map(|p| p.1)
                .fold(0., f64::max);
            (0.0..max * 1.1, "Probability density")
        };
        let mut chart = ChartBuilder::on(&area)
            .margin(32)
            .x_label_area_size(96)
            .y_label_area_size(160)
            .build_cartesian_2d(lo..hi, range)?;
        chart
            .configure_mesh()
            .x_desc(label)
            .y_desc(ylabel)
            .x_labels(7)
            .y_labels(7)
            .label_style(("sans-serif", 32))
            .axis_desc_style(("sans-serif", 38))
            .light_line_style(WHITE)
            .draw()?;
        let [all, off, clean] = data;
        chart.draw_series(LineSeries::new(all, gray.stroke_width(7)))?;
        chart.draw_series(DashedLineSeries::new(off, 16, 12, blue.stroke_width(5)))?;
        chart.draw_series(clean.into_iter().map(|p| Circle::new(p, 5, green.filled())))?;
        chart.draw_series(LineSeries::new(model, red.stroke_width(3)))?;
        root.present()?;
    }
    Ok(())
}

fn distributions(
    npz: &mut NamedNpz,
    plane: &Array2<Complex32>,
    classes: &[u8],
    scale: f64,
    path: &Path,
    title: &str,
) -> io::Result<()> {
    let (rows, cols) = plane.dim();
    let shape = [rows.div_ceil(BLOCK), cols.div_ceil(BLOCK)];
    let mut squares = vec![0.; shape[0] * shape[1]];
    let mut counts = vec![0u64; squares.len()];
    let mut re = Histogram::new(-6. * scale, 6. * scale);
    let mut im = Histogram::new(-6. * scale, 6. * scale);
    let mut amp = Histogram::new(0., 8. * scale);
    let mut power = Histogram::new(0., 24. * scale * scale);
    let mut phase = Histogram::new(-PI, PI);
    for (i, (&v, &class)) in plane.iter().zip(classes).enumerate() {
        if class == 0 {
            continue;
        }
        let z = widen(v);
        let p = z.norm_sqr();
        re.add(z.re, class);
        im.add(z.im, class);
        amp.add(p.sqrt(), class);
        power.add(p, class);
        if p > 0. {
            phase.add(z.arg(), class);
        }
        if class == 3 {
            let b = (i / cols / BLOCK) * shape[1] + i % cols / BLOCK;
            squares[b] += p;
            counts[b] += 1;
        }
    }
    plot_distributions(path, title, scale, [&amp, &power, &re, &im, &phase])
        .map_err(|err| io::Error::other(err.to_string()))?;
    for (name, h) in [
        ("re", re),
        ("im", im),
        ("amp", amp),
        ("power", power),
        ("phase_rad", phase),
    ] {
        h.save(npz, name)?;
    }
    npz.add_array("block_size", "<u4", &[1], [(BLOCK as u32).to_le_bytes()])?;
    npz.add_array(
        "block_count",
        "<u8",
        &shape,
        counts.iter().map(|x| x.to_le_bytes()),
    )?;
    let rms = squares
        .iter()
        .zip(counts)
        .map(|(s, n)| (s / n as f64).sqrt());
    npz.add_array("block_rms", "<f8", &shape, rms.map(f64::to_le_bytes))
}

fn save_plane(path: &Path, plane: &Array2<Complex32>) -> io::Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    {
        let mut w = BufWriter::with_capacity(65536, file.as_file_mut());
        w.write_all(&make_npy("<c8", plane.shape(), &[]))?;
        for z in plane {
            w.write_all(&z.re.to_le_bytes())?;
            w.write_all(&z.im.to_le_bytes())?;
        }
        w.flush()?;
    }
    file.persist(path)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_scan(
    path: &Path,
    plane: &Array2<Complex32>,
    header: &CorHeader,
    result: &AnalysisResults,
    args: &Args,
    epoch: DateTime<Utc>,
    first: usize,
    print_header: bool,
) -> io::Result<()> {
    let (rows, cols) = plane.dim();
    if rows != result.rate_range.len() || cols != result.delay_range.len() || plane.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "noise-stat: invalid delay-rate plane",
        ));
    }
    let (d0, r0) = result.delay_peak_cell;
    let mask = delay_rate_mask_bounds(&args.mask);
    let mut tmp = Vec::with_capacity(plane.len());
    // 0 invalid, 1 signal axes or masked, 2 high tail, 3 retained.
    let mut classes = Vec::with_capacity(plane.len());
    for ((r, d), &v) in plane.indexed_iter() {
        let delay = result.delay_range[d];
        let rate = result.rate_range[r];
        let class = if !v.is_finite() {
            0
        } else if (rows > 1 && rate == r0)
            || delay == d0
            || in_delay_rate_mask(delay, rate, mask)
            || (!args.rfi.is_empty() && v == Complex32::default())
        {
            1
        } else {
            tmp.push(widen(v).norm_sqr().sqrt());
            3
        };
        classes.push(class);
    }
    let off_sigma = median(&mut tmp) / (2. * LN_2).sqrt();
    let cutoff = if off_sigma > 0. {
        5. * off_sigma
    } else {
        f64::NAN
    };
    for (&z, c) in plane.iter().zip(&mut classes) {
        if *c == 3 && widen(z).norm_sqr() > cutoff * cutoff {
            *c = 2;
        }
    }
    let stats: Vec<_> = (1..=3)
        .map(|level| {
            let samples = plane
                .iter()
                .zip(&classes)
                .filter(move |(_, c)| **c >= level)
                .map(|(&v, _)| widen(v));
            statistics(samples, &mut tmp)
        })
        .collect();
    drop(tmp);
    let field = |row: usize, key: &str| stats[row].iter().find(|(name, _)| *name == key).unwrap().1;
    let scale = [
        off_sigma,
        field(0, "sigma_median"),
        field(0, "sigma_mle"),
        1.,
    ]
    .into_iter()
    .find(|x| x.is_finite() && *x > 0.)
    .unwrap();
    let mut npz = NamedNpz::for_output(NpyMeta::new("noise_stat", cols as u32, rows as u32), path);
    let sanitize = |s: &str| s.trim().replace(['\t', '\r', '\n'], " ");
    let source = sanitize(&header.source_name);
    let baseline = format!(
        "{}-{}",
        sanitize(&header.station1_name),
        sanitize(&header.station2_name)
    );
    let time = epoch.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true);
    let input = sanitize(
        &args
            .input
            .as_ref()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy(),
    );
    let mode = args.primary_search_mode().unwrap_or("fixed");
    let texts = [
        ("input", input.as_str()),
        ("epoch_utc", time.as_str()),
        ("source", source.as_str()),
        ("baseline", baseline.as_str()),
        ("mode", mode),
    ];
    let numbers = [
        ("first_sector", first as f64),
        ("length_s", result.length_f32 as f64),
        ("obsfreq_hz", header.observing_frequency),
        ("bandwidth_hz", header.sampling_speed as f64 / 2.),
        ("n_rate", rows as f64),
        ("n_delay", cols as f64),
        ("n_total", plane.len() as f64),
        ("peak_delay_sample", d0 as f64),
        ("peak_rate_hz", r0 as f64),
        ("res_delay_sample", result.residual_delay as f64),
        ("res_rate_hz", result.residual_rate as f64),
        ("noise_frinz", result.delay_noise as f64),
        ("snr_frinz", result.delay_snr as f64),
        ("clip_amp", cutoff),
        ("n_clipped", field(1, "n_used") - field(2, "n_used")),
    ];
    let mut keys = vec!["set"];
    let mut common = Vec::new();
    for (key, value) in texts {
        npz.add_u8_1d(key, value.as_bytes());
        keys.push(key);
        common.push(value.to_string());
    }
    for (key, value) in numbers {
        npz.add_f64_1d(key, &[value]);
        keys.push(key);
        common.push(value.to_string());
    }
    npz.add_u8_1d("sets", SETS.join(",").as_bytes());
    npz.add_f32_1d("rate_hz", &result.rate_range);
    npz.add_f32_series("delay_sample", result.delay_range.iter().copied());
    npz.add_u8_2d("cell_class", plane.dim(), classes.iter().copied())?;
    for (i, &(key, _)) in stats[0].iter().enumerate() {
        npz.add_f64_series(key, stats.iter().map(|row| row[i].1));
        keys.push(key);
    }
    let title = format!(
        "{source}    {baseline}    {time}    {} s    {mode}",
        result.length_f32
    );
    distributions(&mut npz, plane, &classes, scale, path, &title)?;
    let mut tsv = keys.join("\t");
    tsv.push('\n');
    for (label, row) in SETS.iter().zip(&stats) {
        tsv.push_str(&format!("{label}\t{}", common.join("\t")));
        for (_, value) in row {
            tsv.push_str(&format!("\t{value}"));
        }
        tsv.push('\n');
    }
    save_plane(&path.with_extension("npy"), plane)?;
    npz.write(&path.with_extension("npz"))?;
    std::fs::write(path, tsv)?;
    eprintln!("# noise-stat: {}", path.display());
    if print_header {
        println!("epoch_utc\tlength_s\tset\tn_used\tsigma_iq\tsigma_mle\tsigma_median\tamp_rms\tnoise_frinz\tsource\tbaseline\tinput");
    }
    for (i, label) in SETS.iter().enumerate() {
        println!("{time}\t{}\t{label}\t{:.0}\t{:.7e}\t{:.7e}\t{:.7e}\t{:.7e}\t{:.7e}\t{source}\t{baseline}\t{input}",
            result.length_f32,field(i,"n_used"),field(i,"sigma_iq"),field(i,"sigma_mle"),field(i,"sigma_median"),field(i,"amp_rms"),result.delay_noise);
    }
    Ok(())
}

//! Phase-only global fringe fitting, Schwab & Cotton (1983), §§III–V.
//! Our delay and rate are in seconds and Hz, so both slopes include 2π.
//! A sample on (a,b) has instrumental phase ψ_a - ψ_b.
use anyhow::{ensure, Result};
use frinZ::fft::{process_fft, process_ifft};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use num_complex::{Complex32, Complex64};
use std::f64::consts::{PI, TAU};
use std::ops::AddAssign;

#[cfg(test)]
#[path = "fringe_tests.rs"]
mod tests;

#[derive(Debug, Clone, Copy, Default)]
pub struct Station {
    pub phase_rad: f64,
    pub rate_hz: f64,
    pub tau_s: f64,
}

impl Station {
    pub fn difference(self, other: Self) -> Self {
        Self {
            phase_rad: wrap(self.phase_rad - other.phase_rad),
            rate_hz: self.rate_hz - other.rate_hz,
            tau_s: self.tau_s - other.tau_s,
        }
    }

    pub fn phase(self, time: f64, freq: f64) -> f64 {
        self.phase_rad + TAU * (self.rate_hz * time + self.tau_s * freq)
    }
}

fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

#[derive(Clone, Copy, Default)]
struct Sample {
    unit: Complex32,
    weight: f64,
}

pub struct Baseline {
    a: usize,
    b: usize,
    channels: usize,
    df: f64,
    samples: Vec<Sample>,
}

impl Baseline {
    /// vis has already been corrected for the model phase, bandpass and flags.
    /// Keep |V_model|² in the weights, not the noisy measured amplitudes.
    pub fn new(
        a: usize,
        b: usize,
        channels: usize,
        df: f64,
        vis: &[Complex32],
        model: Option<&[Complex32]>,
        weight: f64,
    ) -> Self {
        let samples = vis
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                let norm = z.norm();
                let w = weight * model.map_or(1.0, |m| f64::from(m[i].norm_sqr()));
                if i % channels == 0
                    || !norm.is_finite()
                    || norm == 0.0
                    || !w.is_finite()
                    || w <= 0.0
                {
                    Sample::default()
                } else {
                    Sample {
                        unit: z / norm,
                        weight: w,
                    }
                }
            })
            .collect();
        Self {
            a,
            b,
            channels,
            df,
            samples,
        }
    }

    pub fn reweight(&mut self, scale: f64) {
        for sample in &mut self.samples {
            sample.weight *= scale;
        }
    }
}

pub struct Options<'a> {
    pub antennas: usize,
    pub reference: usize,
    pub times: &'a [f64],
    pub interval: f64,
    pub padding: u32,
    pub search: bool,
    pub delay_window: &'a [f32],
    pub rate_window: &'a [f32],
    pub max_iter: usize,
}

pub struct Fit {
    pub stations: Vec<Station>,
    pub iterations: usize,
    pub converged: bool,
    /// S₃ divided by the sum of sample weights (range 0..4).
    pub initial_loss: f64,
    pub loss: f64,
    pub samples: usize,
    pub paths: Vec<usize>,
    pub last_step_rad: f64,
}

#[derive(Clone, Copy)]
struct Edge<'a> {
    bl: &'a Baseline,
    reverse: bool,
    stride: usize,
}

impl Edge<'_> {
    fn at(self, row: usize, bin: usize) -> Sample {
        if !bin.is_multiple_of(self.stride) || bin / self.stride >= self.bl.channels {
            return Sample::default();
        }
        let mut s = self.bl.samples[row * self.bl.channels + bin / self.stride];
        if self.reverse {
            s.unit = s.unit.conj();
        }
        s
    }
}

/// Add a single directed path on *coincident* time/frequency samples.
/// In particular, never multiply visibilities at different channel centers.
/// Eq. (16) generalizes to 1/sum(w_i^-2). Apply the additional 1/L
/// path-length factor from the authors' implementation (p. 691, footnote).
fn add_path(grid: &mut [Complex32], channels: usize, rows: &[usize], edges: &[Edge<'_>]) -> bool {
    let step = edges.iter().map(|e| e.stride).max().unwrap();
    let end = edges
        .iter()
        .map(|e| e.bl.channels * e.stride)
        .min()
        .unwrap();
    let mut used = false;
    for (row, &dst) in rows.iter().enumerate() {
        'sample: for k in (step..end).step_by(step) {
            let mut z = Complex32::new(1.0, 0.0);
            let mut inv = 0.0;
            let mut weight = 0.0;
            for edge in edges {
                let s = edge.at(row, k);
                if s.weight <= 0.0 {
                    continue 'sample;
                }
                z *= s.unit;
                weight = s.weight;
                inv += 1.0 / weight.powi(2);
            }
            if edges.len() > 1 {
                weight = 1.0 / (edges.len() as f64 * inv);
            }
            grid[dst * channels + k] += z * weight as f32;
            used = true;
        }
    }
    used
}

fn in_window(value: f64, limits: &[f32]) -> bool {
    match limits {
        &[a, b] => value >= f64::from(a.min(b)) && value <= f64::from(a.max(b)),
        _ => true,
    }
}

fn peak(grid: &[Complex32], channels: usize, fs: i32, opt: &Options<'_>) -> Result<Station> {
    if !opt.search {
        let z = grid.iter().copied().sum::<Complex32>();
        return Ok(Station {
            phase_rad: z.arg() as f64,
            ..Default::default()
        });
    }
    let fft = (2 * channels) as i32;
    let (fr, n) = process_fft(
        grid,
        (grid.len() / channels) as i32,
        fft,
        fs,
        &[],
        opt.padding,
    );
    let plane = process_ifft(&fr, fft, n);
    let mut best = Station::default();
    let mut power = 0.0;
    for (r, row) in plane.outer_iter().enumerate() {
        let rate = (r as f64 - (n / 2) as f64) / (n as f64 * opt.interval);
        if !in_window(rate, opt.rate_window) {
            continue;
        }
        for (d, z) in row.iter().enumerate() {
            let delay = d as f64 + 1.0 - channels as f64;
            if !in_window(delay, opt.delay_window) {
                continue;
            }
            let p = z.norm_sqr();
            let tau = delay / fs as f64;
            if p > power || (p == power && tau.abs() < best.tau_s.abs()) {
                best = Station {
                    phase_rad: z.arg() as f64,
                    rate_hz: rate,
                    tau_s: tau,
                };
                power = p;
            }
        }
    }
    ensure!(
        power.is_finite() && power > 0.0,
        "no usable global FFT peak in search window"
    );
    Ok(best)
}

/// Section IV. Accumulate paths from the target *to* the reference,
/// so that a positive phase slope in the FFT is a positive station slope.
fn initialize(
    data: &[Baseline],
    opt: &Options<'_>,
    active: &[usize],
) -> Result<(Vec<Station>, Vec<usize>)> {
    let n = opt.antennas;
    let p = opt.reference;
    let df = data.iter().map(|b| b.df).fold(f64::INFINITY, f64::min);
    let mut edges = std::collections::HashMap::new();
    let mut channels = 0;
    for bl in data {
        let stride = (bl.df / df).round() as usize;
        ensure!(
            (bl.df / df - stride as f64).abs() < 1e-8,
            "incompatible channel spacings for global FFT ({} vs {} Hz)",
            bl.df,
            df
        );
        channels = channels.max(stride * bl.channels);
        let edge = Edge {
            bl,
            reverse: false,
            stride,
        };
        edges.insert((bl.a, bl.b), edge);
        edges.insert(
            (bl.b, bl.a),
            Edge {
                reverse: true,
                ..edge
            },
        );
    }
    let graph = |a, b| edges.get(&(a, b)).copied();
    let fs = (2.0 * channels as f64 * df).round() as i32;
    let rows: Vec<_> = opt
        .times
        .iter()
        .map(|t| (t / opt.interval).round() as usize)
        .collect();
    let last = *rows.last().unwrap();
    ensure!(
        last < 16 * rows.len() && rows.windows(2).all(|r| r[0] < r[1]),
        "sector spacing is incompatible with the FFT grid; use a shorter --length"
    );
    let mut grid = vec![Complex32::default(); channels * (last + 1)];
    let mut seed = vec![Station::default(); n];
    let mut paths = vec![0; n];
    for &a in active {
        if a == p {
            continue;
        }
        grid.fill(Complex32::default());
        let mut add = |edges: &[Edge<'_>]| {
            paths[a] += usize::from(add_path(&mut grid, channels, &rows, edges));
        };
        if let Some(e) = graph(a, p) {
            add(&[e]);
        }
        for &j in active {
            if j == p || j == a {
                continue;
            }
            if let (Some(aj), Some(jp)) = (graph(a, j), graph(j, p)) {
                add(&[aj, jp]);
            }
            // One three-baseline path per unordered pair of intermediates.
            for &k in active {
                if k <= j || k == a || k == p {
                    continue;
                }
                if let (Some(ak), Some(kj), Some(jp)) = (graph(a, k), graph(k, j), graph(j, p)) {
                    add(&[ak, kj, jp]);
                } else if let (Some(aj), Some(jk), Some(kp)) =
                    (graph(a, j), graph(j, k), graph(k, p))
                {
                    add(&[aj, jk, kp]);
                }
            }
        }
        if paths[a] > 0 {
            seed[a] = peak(&grid, channels, fs, opt)?;
        }
    }
    // Sparse arrays can have paths longer than three hops, or no common
    // unflagged channels. Transfer a seed through an already solved neighbor.
    let mut known: Vec<_> = (0..n).map(|a| a == p || paths[a] != 0).collect();
    while active.iter().any(|&a| !known[a]) {
        let mut progress = false;
        for &a in active {
            if known[a] {
                continue;
            }
            for &b in active {
                if !known[b] {
                    continue;
                }
                if let Some(e) = graph(a, b) {
                    grid.fill(Complex32::default());
                    if add_path(&mut grid, channels, &rows, &[e]) {
                        let delta = peak(&grid, channels, fs, opt)?;
                        seed[a] = Station {
                            phase_rad: wrap(seed[b].phase_rad + delta.phase_rad),
                            rate_hz: seed[b].rate_hz + delta.rate_hz,
                            tau_s: seed[b].tau_s + delta.tau_s,
                        };
                        known[a] = true;
                        progress = true;
                        break;
                    }
                }
            }
        }
        ensure!(progress, "no unflagged path to reference antenna {p}");
    }
    Ok((seed, paths))
}

// Center and scale both axes before forming the Hessian. Variables are
// phase at the common center, and total phase change (radians) in t and ν.
// The public result is transformed back to the first sector and channel 0.
struct Problem<'a> {
    data: &'a [Baseline],
    times: &'a [f64],
    duration: f64,
    bandwidth: f64,
    index: Vec<Option<usize>>,
}

impl Problem<'_> {
    /// Check the rank of the sampled phase model independently of the
    /// current residuals. A connected graph alone does not guarantee that
    /// all three unknowns can be measured (e.g. only one usable channel).
    fn check_rank(&self, n: usize) -> Result<()> {
        let mut gram = DMatrix::<f64>::zeros(n, n);
        for bl in self.data {
            let mut block = Matrix3::<f64>::zeros();
            for (&t, row) in self.times.iter().zip(bl.samples.chunks_exact(bl.channels)) {
                let u = t / self.duration - 0.5;
                let (mut count, mut sum, mut sum2) = (0.0, 0.0, 0.0);
                for (k, s) in row.iter().enumerate() {
                    if s.weight > 0.0 {
                        let f = k as f64 * bl.df / self.bandwidth - 0.5;
                        count += 1.0;
                        sum += f;
                        sum2 += f * f;
                    }
                }
                block += Matrix3::new(
                    count,
                    count * u,
                    sum,
                    count * u,
                    count * u * u,
                    sum * u,
                    sum,
                    sum * u,
                    sum2,
                );
            }
            let ends = [(self.index[bl.a], 1.0), (self.index[bl.b], -1.0)];
            for (i, si) in ends {
                for (j, sj) in ends {
                    if let (Some(i), Some(j)) = (i, j) {
                        gram.fixed_view_mut::<3, 3>(i, j)
                            .add_assign(block * (si * sj));
                    }
                }
            }
        }
        let eig = gram.symmetric_eigen().eigenvalues;
        ensure!(
            eig.min() > 1e-13 * eig.max(),
            "insufficient independent time or frequency samples for phase, delay and rate"
        );
        Ok(())
    }

    fn pack(&self, seed: &[Station]) -> DVector<f64> {
        let mut x = DVector::zeros(3 * self.index.iter().flatten().count());
        for (s, &idx) in seed.iter().zip(&self.index) {
            if let Some(i) = idx {
                x[i + 1] = TAU * s.rate_hz * self.duration;
                x[i + 2] = TAU * s.tau_s * self.bandwidth;
                x[i] = s.phase_rad + 0.5 * (x[i + 1] + x[i + 2]);
            }
        }
        x
    }

    fn unpack(&self, x: &DVector<f64>) -> Vec<Station> {
        self.index
            .iter()
            .map(|idx| match *idx {
                None => Station::default(),
                Some(i) => Station {
                    phase_rad: wrap(x[i] - 0.5 * (x[i + 1] + x[i + 2])),
                    rate_hz: x[i + 1] / (TAU * self.duration),
                    tau_s: x[i + 2] / (TAU * self.bandwidth),
                },
            })
            .collect()
    }

    /// Eq. (12). For a residual δ = predicted - observed the derivatives
    /// of the chord distance squared are 2 sin δ and 2 cos δ. Accumulate
    /// one 3x3 block per baseline, then scatter with signs (+1,-1).
    fn evaluate(
        &self,
        x: &DVector<f64>,
        mut derivatives: Option<(&mut DVector<f64>, &mut DMatrix<f64>)>,
    ) -> f64 {
        let mut cost = 0.0;
        let mut compensation = 0.0;
        for bl in self.data {
            let ends = [(self.index[bl.a], 1.0), (self.index[bl.b], -1.0)];
            let mut dx = Vector3::zeros();
            for (i, sign) in ends {
                if let Some(i) = i {
                    dx += x.fixed_rows::<3>(i) * sign;
                }
            }
            let df = bl.df / self.bandwidth;
            let step = Complex64::from_polar(1.0, dx[2] * df);
            let mut g = Vector3::<f64>::zeros();
            let mut h = Matrix3::<f64>::zeros();
            for (&t, row) in self.times.iter().zip(bl.samples.chunks_exact(bl.channels)) {
                let u = t / self.duration - 0.5;
                let mut pred = Complex64::from_polar(1.0, dx[0] + dx[1] * u - 0.5 * dx[2]);
                for (k, sample) in row.iter().enumerate() {
                    let w = sample.weight;
                    if w > 0.0 {
                        let z = Complex64::new(sample.unit.re.into(), sample.unit.im.into());
                        let term = w * (pred - z).norm_sqr() - compensation;
                        let next = cost + term;
                        compensation = (next - cost) - term;
                        cost = next;
                        if derivatives.is_some() {
                            let residual = pred * z.conj();
                            let v = k as f64 * df - 0.5;
                            let jac = Vector3::new(1.0, u, v);
                            g += jac * (2.0 * w * residual.im);
                            h += (jac * jac.transpose()) * (2.0 * w * residual.re);
                        }
                    }
                    pred *= step;
                    // Limit magnitude drift on long spectra.
                    if k % 64 == 63 {
                        pred /= pred.norm();
                    }
                }
            }
            if let Some((grad, hessian)) = &mut derivatives {
                for (i, sign) in ends {
                    if let Some(i) = i {
                        for r in 0..3 {
                            grad[i + r] += sign * g[r];
                            for (j, other) in ends {
                                if let Some(j) = j {
                                    for c in 0..3 {
                                        hessian[(i + r, j + c)] += sign * other * h[(r, c)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cost
    }
}

/// Appendix, Eqs. (17)-(18). Preserve positive-definite Newton steps.
/// For indefinite H use Greenstadt's eigenvalue modification.
fn direction(h: DMatrix<f64>, grad: &DVector<f64>) -> (DVector<f64>, bool) {
    if let Some(chol) = h.clone().cholesky() {
        return (-chol.solve(grad), true);
    }
    let eig = h.symmetric_eigen();
    let floor = eig.eigenvalues.amax().max(f64::MIN_POSITIVE) * 1e-6;
    let mut y = eig.eigenvectors.transpose() * grad;
    for (yi, &lambda) in y.iter_mut().zip(&eig.eigenvalues) {
        *yi /= -lambda.max(floor);
    }
    (eig.eigenvectors * y, false)
}

pub fn fit(data: &[Baseline], opt: &Options<'_>) -> Result<Fit> {
    ensure!(
        !data.is_empty() && opt.reference < opt.antennas,
        "invalid reference or empty array"
    );
    ensure!(
        opt.times.len() >= 2 && opt.interval > 0.0,
        "global fringe fitting requires at least two time samples to measure rate"
    );
    let mut present = vec![false; opt.antennas];
    let mut bandwidth = 0.0_f64;
    let mut weight = 0.0;
    let mut samples = 0;
    for bl in data {
        ensure!(
            bl.a < opt.antennas && bl.b < opt.antennas && bl.a != bl.b,
            "invalid baseline"
        );
        ensure!(
            bl.samples.len() == opt.times.len() * bl.channels,
            "inconsistent visibility shape"
        );
        present[bl.a] = true;
        present[bl.b] = true;
        bandwidth = bandwidth.max(bl.df * bl.channels as f64);
        for s in &bl.samples {
            if s.weight > 0.0 {
                samples += 1;
                weight += s.weight;
            }
        }
    }
    ensure!(
        weight > 0.0 && weight.is_finite(),
        "no usable weighted visibility samples"
    );
    ensure!(
        present[opt.reference],
        "reference antenna {} absent",
        opt.reference
    );
    let active: Vec<_> = (0..opt.antennas).filter(|&a| present[a]).collect();
    let mut index = vec![None; opt.antennas];
    for (i, &a) in active.iter().filter(|&&a| a != opt.reference).enumerate() {
        index[a] = Some(3 * i);
    }
    ensure!(
        opt.times[0] == 0.0 && opt.times.windows(2).all(|pair| pair[1] > pair[0]),
        "sector times must be strictly increasing"
    );
    let (seed, paths) = initialize(data, opt, &active)?;
    let problem = Problem {
        data,
        times: opt.times,
        duration: *opt.times.last().unwrap(),
        bandwidth,
        index,
    };
    let mut x = problem.pack(&seed);
    let n = x.len();
    problem.check_rank(n)?;
    let mut cost = problem.evaluate(&x, None);
    let initial_loss = cost / weight;
    let mut iterations = 0;
    let mut converged = false;
    let mut last_step_rad = 0.0;
    // Fig. 1. Backtracking always evaluates S3 on the full native grids.
    for _ in 0..=opt.max_iter {
        let mut grad = DVector::zeros(n);
        let mut h = DMatrix::zeros(n, n);
        problem.evaluate(&x, Some((&mut grad, &mut h)));
        let (step, positive) = direction(h, &grad);
        ensure!(
            step.iter().all(|x| x.is_finite()),
            "non-finite global fringe step"
        );
        last_step_rad = step.amax();
        // Test the *undamped* proposal. A tiny line-search multiplier
        // does not by itself indicate convergence to a minimum.
        // 1e-7 rad across the full band or interval is < 1.6e-8
        // fringe cycles. Below this, differences of S3 can round to zero.
        if positive && last_step_rad <= 1e-7 {
            converged = true;
            break;
        }
        if iterations == opt.max_iter {
            break;
        }
        // An eigenvalue near zero can otherwise jump many FFT aliases.
        let mut alpha = (TAU / last_step_rad).min(1.0);
        let mut accepted = false;
        for _ in 0..48 {
            let trial = &x + alpha * &step;
            let next = problem.evaluate(&trial, None);
            if next < cost {
                x = trial;
                cost = next;
                iterations += 1;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    ensure!(cost.is_finite(), "non-finite global fringe objective");
    Ok(Fit {
        stations: problem.unpack(&x),
        iterations,
        converged,
        initial_loss,
        loss: cost / weight,
        samples,
        paths,
        last_step_rad,
    })
}

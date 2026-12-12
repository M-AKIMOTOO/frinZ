use super::known_pulsar::{
    determine_gating, fold_profile, valid_time_window, DetectedBand, GatingResult, KnownArgs,
    Observation, SectorData, VisibilityGate, VisibilitySums,
};
use super::shared::{dispersion_delays, output_stem, phase_bin, Progress};
use anyhow::{ensure, Context, Result};
use clap::Args;
use num_complex::Complex;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

#[derive(Args, Debug)]
pub(crate) struct DiagnosticsArgs {
    /// 等間隔に走査する周期 [秒]。省略時は名目周期に固定。
    #[arg(long, value_name = "MIN:MAX:COUNT")]
    period_grid: Option<Grid>,

    /// 等間隔に走査する DM [pc cm^-3]。省略時は名目 DM に固定。
    #[arg(long, value_name = "MIN:MAX:COUNT")]
    dm_grid: Option<Grid>,

    /// 固定ゲートのオン・オフ統計を集計する時間ブロック幅 [秒]。
    #[arg(long, value_name = "SECONDS", value_parser = positive_seconds)]
    noise_block_seconds: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Grid {
    min: f64,
    max: f64,
    count: usize,
}

impl Grid {
    fn fixed(value: f64) -> Self {
        Self {
            min: value,
            max: value,
            count: 1,
        }
    }

    fn at(self, index: usize) -> f64 {
        if index + 1 == self.count {
            self.max
        } else {
            let step = (self.max - self.min) / (self.count - 1) as f64;
            self.min + index as f64 * step
        }
    }
}

impl FromStr for Grid {
    type Err = String;

    fn from_str(input: &str) -> std::result::Result<Self, Self::Err> {
        let bounds = || -> Option<Self> {
            let (min, rest) = input.split_once(':')?;
            let (max, count) = rest.split_once(':')?;
            Some(Self {
                min: min.parse().ok()?,
                max: max.parse().ok()?,
                count: count.parse().ok()?,
            })
        };
        let grid = bounds().ok_or_else(|| "expected MIN:MAX:COUNT".to_string())?;
        if !(grid.min.is_finite()
            && grid.max.is_finite()
            && grid.min >= 0.0
            && grid.max > grid.min
            && grid.count >= 2)
        {
            return Err("grid requires finite 0 <= MIN < MAX and COUNT >= 2".into());
        }
        if grid.at(1) <= grid.min || grid.at(grid.count - 2) >= grid.max {
            return Err("grid spacing is smaller than floating-point precision".into());
        }
        Ok(grid)
    }
}

fn positive_seconds(input: &str) -> std::result::Result<f64, String> {
    let seconds: f64 = input.parse().map_err(|_| "expected seconds")?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err("block width must be finite and positive".into());
    }
    Ok(seconds)
}

impl DiagnosticsArgs {
    pub(crate) fn validate(&self, on_duty: f64) -> Result<()> {
        if let Some(grid) = self.period_grid {
            ensure!(grid.min > 0.0, "--period-grid MIN must be positive");
        }
        if self.period_grid.is_some() || self.dm_grid.is_some() {
            ensure!(on_duty > 0.0, "period/DM trials require --on-duty > 0");
        }
        Ok(())
    }

    pub(crate) fn run(
        &self,
        output_dir: &Path,
        cli: &KnownArgs,
        observation: &Observation,
        band: &DetectedBand,
        gating: &GatingResult,
        valid_window: (f64, f64),
    ) -> Result<()> {
        let sweep = self.period_grid.is_some() || self.dm_grid.is_some();
        if !sweep && self.noise_block_seconds.is_none() {
            return Ok(());
        }
        let stem = output_stem(&cli.input);
        let mut masked = vec![false; observation.frequencies.len()];
        for &channel in &observation.rfi_report.masked_channels {
            masked[channel] = true;
        }
        let channels = masked
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| (!flag).then_some(i))
            .collect::<Vec<_>>();
        ensure!(
            !channels.is_empty(),
            "gating diagnostics require at least one unmasked channel"
        );

        let outputs = DiagnosticOutputs {
            directory: output_dir,
            stem: &stem,
            observation,
            channels: &channels,
        };
        let mut report = outputs.create("gating_diagnostics.txt")?;
        let start = Instant::now();
        writeln!(report, "Pulsar gating diagnostics")?;
        writeln!(report, "Input = {}", cli.input.display())?;
        let header = &observation.header;
        writeln!(
            report,
            "Source = {}, baseline = {} - {}",
            header.source_name, header.station1_name, header.station2_name
        )?;
        writeln!(
            report,
            "Sectors = {} (skip={}, length={})",
            observation.sectors.len(),
            cli.skip,
            cli.length
        )?;
        writeln!(report, "Nominal period [s] = {:.16e}", cli.period)?;
        writeln!(
            report,
            "Nominal DM [pc cm^-3] = {}",
            cli.dm
                .map_or_else(|| "none (applied 0)".into(), |dm| dm.to_string())
        )?;
        writeln!(
            report,
            "Phase bins = {}, on duty = {}, unmasked channels = {}/{}",
            cli.bins,
            cli.on_duty,
            channels.len(),
            masked.len()
        )?;
        let origin = observation.sectors[0].center_s();
        let last = observation.sectors.last().unwrap();
        let elapsed = last.end_s - observation.sectors[0].start_s;
        let exposure = band.weights.iter().sum::<f64>();
        writeln!(
            report,
            "Sector time span [s] = {elapsed:.9}, effective exposure [s] = {exposure:.9}"
        )?;
        if observation.sectors.len() > 1 {
            let cadence = (last.center_s() - origin) / (observation.sectors.len() - 1) as f64;
            let delays =
                dispersion_delays(&observation.frequencies, observation.frequencies[0], 1.0);
            let sweep_per_dm = delays.last().unwrap().abs();
            let sweep_s = sweep_per_dm * cli.dm.unwrap_or(0.0);
            writeln!(report, "Mean sector center interval [s] = {cadence:.12}")?;
            writeln!(report, "Band-edge delay at nominal DM [s] = {sweep_s:.12}")?;
            if sweep_per_dm > 0.0 {
                writeln!(
                    report,
                    "DM for one mean sector interval across the band [pc cm^-3] = {:.9}",
                    cadence / sweep_per_dm
                )?;
            }
        }
        writeln!(
            report,
            "Channel spacing [MHz] = {:.9}",
            header.sampling_speed as f64 / header.fft_point as f64 / 1e6
        )?;
        writeln!(
            report,
            "Phase origin [s from first selected sector start] = {origin:.9}"
        )?;
        writeln!(
            report,
            "Dispersion reference [MHz] = {:.9}",
            observation.frequencies[0]
        )?;
        writeln!(report, "Nominal folded profile S/N = {:.9e}", gating.snr)?;
        writeln!(
            report,
            "Nominal gating products and on/off bin lists = {stem}_summary.txt"
        )?;
        writeln!(report, "Folding uses sector midpoints and effective exposure weights. Linear interpolation operates on detected amplitudes. Large timestamp gaps and invalid samples remain missing.")?;
        writeln!(report, "The band amplitude is a sum of detected channel amplitudes. The band complex value requires usable gate means for all unmasked channels and weights those channels equally.")?;
        writeln!(report, "Visibility gating shifts the phase assignment of each original complex sample. It uses the input fringe phase and amplitude scale directly.")?;
        writeln!(report, "The period is constant in the observation frame. Within-sector and within-channel smearing limit time resolution.")?;

        if sweep {
            let periods = self.period_grid.unwrap_or(Grid::fixed(cli.period));
            let dms = self.dm_grid.unwrap_or(Grid::fixed(cli.dm.unwrap_or(0.0)));
            outputs.run_grid(cli, band, periods, dms, &mut report)?;
        }
        if let Some(seconds) = self.noise_block_seconds {
            outputs.run_blocks(cli, gating, valid_window, seconds, &mut report)?;
        }
        writeln!(
            report,
            "\nDiagnostic runtime [s] = {:.3}",
            start.elapsed().as_secs_f64()
        )?;
        report.flush()?;
        eprintln!(
            "[pulsar_gating] Wrote {stem}_gating_diagnostics.txt ({:.2} s)",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

struct DiagnosticOutputs<'a> {
    directory: &'a Path,
    stem: &'a str,
    observation: &'a Observation,
    channels: &'a [usize],
}

impl DiagnosticOutputs<'_> {
    fn create(&self, name: &str) -> Result<BufWriter<File>> {
        let path = self.directory.join(format!("{}_{name}", self.stem));
        Ok(BufWriter::new(File::create(&path).with_context(|| {
            format!("failed to write {}", path.display())
        })?))
    }

    fn run_grid(
        &self,
        cli: &KnownArgs,
        band: &DetectedBand,
        periods: Grid,
        dms: Grid,
        report: &mut impl Write,
    ) -> Result<()> {
        let trials = periods
            .count
            .checked_mul(dms.count)
            .context("grid size overflow")?;
        let frequencies = &self.observation.frequencies;
        let weights = band.common_grid_weights(frequencies, dms.count, dms.max, |i| dms.at(i));
        let (start, end) = valid_time_window(&band.channels[0], &weights)
            .context("period/DM grid has no full-band samples common to all trials")?;
        let used = weights.iter().filter(|&&w| w > 0.0).count();
        let exposure: f64 = weights.iter().sum();
        let sectors = &self.observation.sectors;
        let origin = sectors[0].center_s();
        let raw = &sectors[sectors.partition_point(|s| s.center_s() < start)
            ..sectors.partition_point(|s| s.center_s() <= end)];

        let mut csv = self.create("gating_grid.csv")?;
        writeln!(csv, "period_s,dm_pc_cm3,on_exposure_s,off_exposure_s,profile_snr,on_minus_off_amp,vis_diff_re,vis_diff_im")?;
        let mut detailed = if cli.full_output {
            Some(self.create("gating_grid_channels.csv")?)
        } else {
            None
        };
        if let Some(out) = &mut detailed {
            writeln!(
                out,
                "period_s,dm_pc_cm3,channel,freq_mhz,diff_re,diff_im,on_exposure_s,off_exposure_s"
            )?;
        }
        let mut overall = Moments::<5>::default();
        let mut per_channel = vec![Moments::<2>::default(); self.channels.len()];
        let mut best: Option<(f64, f64, f64)> = None;
        let progress = Progress::new("Period/DM trials", trials);

        // Bound queued results while sharing each DM's dedispersed series across periods.
        let batch_size = rayon::current_num_threads();
        for batch_start in (0..dms.count).step_by(batch_size) {
            let batch_end = batch_start.saturating_add(batch_size).min(dms.count);
            let batch = (batch_start..batch_end)
                .into_par_iter()
                .map(|i| {
                    let dm = dms.at(i);
                    let delays = dispersion_delays(frequencies, frequencies[0], dm);
                    let series = band.dedisperse(&delays);
                    let results = (0..periods.count)
                        .into_par_iter()
                        .map(|j| {
                            let period = periods.at(j);
                            let profile = fold_profile(&series, &weights, period, cli.bins)?;
                            let gating = determine_gating(&profile, cli.on_duty);
                            let labels = gating.bin_labels(cli.bins);
                            let (difference, exposures) =
                                amplitude_contrast(&series, &weights, period, &labels);
                            let vis_gate = VisibilityGate {
                                period,
                                origin,
                                labels: &labels,
                                delays: &delays,
                                reference_window: (f64::NEG_INFINITY, f64::INFINITY),
                            };
                            let sums = vis_gate.accumulate(raw, self.channels);
                            progress.advance();
                            Ok((period, difference, exposures, gating.snr, sums))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok((dm, results))
                })
                .collect::<Result<Vec<_>>>()?;

            for (dm, results) in batch {
                for (period, difference, exposures, snr, sums) in results {
                    let band_diff = channel_mean(&sums, |s| s.mean(1) - s.mean(0));
                    let snr = if difference.is_finite() {
                        snr
                    } else {
                        f64::NAN
                    };
                    writeln!(csv, "{period:.16e},{dm:.16e},{:.9},{:.9},{snr:.9e},{difference:.12e},{:.12e},{:.12e}",
                        exposures[1], exposures[0], band_diff.re, band_diff.im)?;
                    overall.add([period, dm, difference, band_diff.re, band_diff.im]);
                    if difference.is_finite() && best.is_none_or(|(_, _, score)| difference > score)
                    {
                        best = Some((period, dm, difference));
                    }
                    for ((&channel, stats), sum) in
                        self.channels.iter().zip(&mut per_channel).zip(sums)
                    {
                        let d = sum.mean(1) - sum.mean(0);
                        stats.add([d.re, d.im]);
                        if let Some(out) = &mut detailed {
                            let freq = frequencies[channel];
                            writeln!(out, "{period:.16e},{dm:.16e},{channel},{freq:.9},{:.12e},{:.12e},{:.9},{:.9}",
                                d.re, d.im, sum.exposure[1], sum.exposure[0])?;
                        }
                    }
                }
            }
        }
        csv.flush()?;
        if let Some(out) = &mut detailed {
            out.flush()?;
        }

        let grid_names = [
            "period_s",
            "dm_pc_cm3",
            "on_minus_off_amp",
            "diff_re",
            "diff_im",
        ];
        let mut covariance = self.create("gating_grid_covariance.csv")?;
        writeln!(covariance, "{COVARIANCE_HEADER}")?;
        overall.write(&mut covariance, "band", None, grid_names)?;
        for (&channel, stats) in self.channels.iter().zip(&per_channel) {
            stats.write(
                &mut covariance,
                "channel",
                Some((channel, frequencies[channel])),
                DIFF_NAMES,
            )?;
        }
        covariance.flush()?;

        writeln!(report, "\nPeriod/DM grid")?;
        writeln!(
            report,
            "Period [s] = {:.16e} to {:.16e} ({} points)",
            periods.min, periods.max, periods.count
        )?;
        writeln!(
            report,
            "DM [pc cm^-3] = {:.16e} to {:.16e} ({} points)",
            dms.min, dms.max, dms.count
        )?;
        writeln!(report, "Common amplitude exposure = {exposure:.9} s in {used} sectors, center interval [{start:.9}, {end:.9}] s")?;
        writeln!(report, "Complex trials use the same raw sectors with centers inside this interval. Each trial reselects its gate from the common-support amplitude fold.")?;
        writeln!(report, "Band covariance uses {} of {trials} trials with all quantities defined. Each channel has its own valid count.", overall.count)?;
        if let Some((period, dm, contrast)) = best {
            writeln!(report, "Largest on-minus-off amplitude = {contrast:.12e} at P={period:.16e} s, DM={dm:.16e} pc cm^-3")?;
            if (periods.count > 1 && (period == periods.min || period == periods.max))
                || (dms.count > 1 && (dm == dms.min || dm == dms.max))
            {
                writeln!(
                    report,
                    "The maximum lies at the boundary of a scanned axis."
                )?;
            }
        } else {
            writeln!(
                report,
                "Largest on-minus-off amplitude = unavailable (no trial has both gates)"
            )?;
        }
        overall.summarize(report, grid_names)?;
        writeln!(report, "Sample covariance uses equally weighted valid trials and N-1. It describes sensitivity over the chosen grid. P/DM entries reflect the spacing and bounds of the tested values.")?;
        writeln!(
            report,
            "Files = {}_gating_grid.csv, {}_gating_grid_covariance.csv",
            self.stem, self.stem
        )?;
        if detailed.is_some() {
            writeln!(
                report,
                "Per-channel trials = {}_gating_grid_channels.csv",
                self.stem
            )?;
        }
        Ok(())
    }

    fn run_blocks(
        &self,
        cli: &KnownArgs,
        gating: &GatingResult,
        window: (f64, f64),
        width: f64,
        report: &mut impl Write,
    ) -> Result<()> {
        let sectors = &self.observation.sectors;
        let frequencies = &self.observation.frequencies;
        let origin = sectors[0].center_s();
        let delays = dispersion_delays(frequencies, frequencies[0], cli.dm.unwrap_or(0.0));
        let labels = gating.bin_labels(cli.bins);
        let gate = VisibilityGate {
            period: cli.period,
            origin,
            labels: &labels,
            delays: &delays,
            reference_window: window,
        };
        let block_index = |sector: &SectorData| (sector.center_s() / width).floor();
        let blocks = || sectors.chunk_by(|a, b| block_index(a) == block_index(b));
        let mut csv = self.create("gating_noise_blocks.csv")?;
        writeln!(csv, "block_start_s,block_end_s,sectors,mean_on_exposure_s,mean_off_exposure_s,off_re,off_im,diff_re,diff_im")?;
        let mut band_off = Moments::<2>::default();
        let mut band_diff = Moments::<2>::default();
        let mut channel_off = vec![Moments::<2>::default(); self.channels.len()];
        let mut channel_diff = channel_off.clone();
        let count = blocks().count();
        let progress = Progress::new("Noise time blocks", count);
        for block in blocks() {
            let sums = gate.accumulate(block, self.channels);
            let off = channel_mean(&sums, |s| s.mean(0));
            let diff = channel_mean(&sums, |s| s.mean(1) - s.mean(0));
            band_off.add([off.re, off.im]);
            band_diff.add([diff.re, diff.im]);
            let mut exposure = [0.0; 2];
            for ((sum, off_stats), diff_stats) in
                sums.iter().zip(&mut channel_off).zip(&mut channel_diff)
            {
                let off = sum.mean(0);
                let diff = sum.mean(1) - off;
                off_stats.add([off.re, off.im]);
                diff_stats.add([diff.re, diff.im]);
                exposure[0] += sum.exposure[0];
                exposure[1] += sum.exposure[1];
            }
            let n = self.channels.len() as f64;
            let start = block_index(&block[0]) * width;
            writeln!(
                csv,
                "{start:.9},{:.9},{},{:.9},{:.9},{:.12e},{:.12e},{:.12e},{:.12e}",
                start + width,
                block.len(),
                exposure[1] / n,
                exposure[0] / n,
                off.re,
                off.im,
                diff.re,
                diff.im
            )?;
            progress.advance();
        }
        csv.flush()?;

        let mut covariance = self.create("gating_noise_covariance.csv")?;
        writeln!(covariance, "{COVARIANCE_HEADER}")?;
        band_off.write(&mut covariance, "band_off", None, OFF_NAMES)?;
        band_diff.write(&mut covariance, "band_on_minus_off", None, DIFF_NAMES)?;
        for ((&channel, off), diff) in self.channels.iter().zip(&channel_off).zip(&channel_diff) {
            let location = Some((channel, frequencies[channel]));
            off.write(&mut covariance, "channel_off", location, OFF_NAMES)?;
            diff.write(
                &mut covariance,
                "channel_on_minus_off",
                location,
                DIFF_NAMES,
            )?;
        }
        covariance.flush()?;

        writeln!(report, "\nFixed-gate time blocks")?;
        writeln!(
            report,
            "Block width [s] = {width}, nonempty blocks = {count}"
        )?;
        writeln!(report, "Time blocks are aligned to the first selected sector start. The nominal phase gate is reused throughout. Short or partially exposed blocks are retained, with exposure recorded in the CSV.")?;
        writeln!(
            report,
            "Usable band blocks = {} (off), {} (on-minus-off)",
            band_off.count, band_diff.count
        )?;
        band_off.summarize(report, OFF_NAMES)?;
        band_diff.summarize(report, DIFF_NAMES)?;
        writeln!(report, "Sample covariance (N-1) describes scatter among equally weighted block means. The off statistic can include receiver noise, RFI, sky/background signal, fringe rotation and calibration drift. Attributing it to individual error sources requires independent measurements or calibration information.")?;
        writeln!(
            report,
            "Files = {}_gating_noise_blocks.csv, {}_gating_noise_covariance.csv",
            self.stem, self.stem
        )?;
        Ok(())
    }
}

fn amplitude_contrast(
    series: &[(f64, f64)],
    weights: &[f64],
    period: f64,
    labels: &[Option<usize>],
) -> (f64, [f64; 2]) {
    let mut exposure = [0.0; 2];
    let mut total = [0.0; 2];
    for (&(time, amp), &weight) in series.iter().zip(weights) {
        if weight > 0.0 && amp.is_finite() {
            let bin = phase_bin(time, series[0].0, period, labels.len());
            if let Some(gate) = labels[bin] {
                exposure[gate] += weight;
                total[gate] += weight * amp;
            }
        }
    }
    (total[1] / exposure[1] - total[0] / exposure[0], exposure)
}

fn channel_mean(
    sums: &[VisibilitySums],
    value: impl Fn(&VisibilitySums) -> Complex<f64>,
) -> Complex<f64> {
    sums.iter().map(value).sum::<Complex<f64>>() / sums.len() as f64
}

const COVARIANCE_HEADER: &str = "scope,channel,freq_mhz,x,y,n,mean_x,mean_y,covariance";
const DIFF_NAMES: [&str; 2] = ["diff_re", "diff_im"];
const OFF_NAMES: [&str; 2] = ["off_re", "off_im"];

#[derive(Clone)]
struct Moments<const N: usize> {
    count: usize,
    mean: [f64; N],
    scatter: [[f64; N]; N],
}

impl<const N: usize> Default for Moments<N> {
    fn default() -> Self {
        Self {
            count: 0,
            mean: [0.0; N],
            scatter: [[0.0; N]; N],
        }
    }
}

impl<const N: usize> Moments<N> {
    fn add(&mut self, values: [f64; N]) {
        if !values.iter().all(|v| v.is_finite()) {
            return;
        }
        self.count += 1;
        let n = self.count as f64;
        let delta: [f64; N] = std::array::from_fn(|i| values[i] - self.mean[i]);
        for (i, &d) in delta.iter().enumerate() {
            self.mean[i] += d / n;
            for (j, &other) in delta.iter().enumerate().skip(i) {
                self.scatter[i][j] += d * other * ((n - 1.0) / n);
            }
        }
    }

    fn covariance(&self, i: usize, j: usize) -> f64 {
        if self.count >= 2 {
            self.scatter[i][j] / (self.count - 1) as f64
        } else {
            f64::NAN
        }
    }

    fn write(
        &self,
        out: &mut impl Write,
        scope: &str,
        location: Option<(usize, f64)>,
        names: [&str; N],
    ) -> Result<()> {
        let (channel, freq) = location.map_or_else(
            || (String::new(), String::new()),
            |(i, f)| (i.to_string(), format!("{f:.9}")),
        );
        for (i, &x) in names.iter().enumerate() {
            for (j, &y) in names.iter().enumerate().skip(i) {
                let mx = if self.count > 0 {
                    self.mean[i]
                } else {
                    f64::NAN
                };
                let my = if self.count > 0 {
                    self.mean[j]
                } else {
                    f64::NAN
                };
                writeln!(
                    out,
                    "{scope},{channel},{freq},{x},{y},{},{mx:.12e},{my:.12e},{:.12e}",
                    self.count,
                    self.covariance(i, j)
                )?;
            }
        }
        Ok(())
    }

    fn summarize(&self, out: &mut impl Write, names: [&str; N]) -> Result<()> {
        for (i, &x) in names.iter().enumerate() {
            for (j, &y) in names.iter().enumerate().skip(i) {
                writeln!(out, "cov({x}, {y}) = {:.12e}", self.covariance(i, j))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn covariance_uses_paired_finite_values_and_sample_normalization() {
        let mut stats = Moments::<2>::default();
        stats.add([1.0e9 + 1.0, -2.0]);
        assert!(stats.covariance(0, 0).is_nan());
        stats.add([f64::NAN, 30.0]);
        stats.add([1.0e9 + 2.0, -4.0]);
        stats.add([1.0e9 + 3.0, -6.0]);
        assert_eq!(stats.count, 3);
        assert_eq!(stats.covariance(0, 0), 1.0);
        assert_eq!(stats.covariance(0, 1), -2.0);
        assert_eq!(stats.covariance(1, 1), 4.0);
    }

    #[test]
    fn dispersed_cor_pulse_reaches_maximum_contrast_at_injected_grid_point() -> Result<()> {
        const PERIOD: f64 = 0.43725;
        const DM: f64 = 8.0;
        const FFT: usize = 64;
        const ROWS: usize = 4096;
        const STRIDE: usize = 128 + FFT * 4;
        const CADENCE_NS: u64 = 4_000_000;
        let mut bytes = vec![0; 256 + ROWS * STRIDE];
        bytes[..4].copy_from_slice(&[0x83, 0xf9, 0xa2, 0x3e]);
        bytes[12..16].copy_from_slice(&192_000_000i32.to_le_bytes());
        bytes[16..24].copy_from_slice(&316e6_f64.to_le_bytes());
        bytes[24..28].copy_from_slice(&(FFT as i32).to_le_bytes());
        bytes[28..32].copy_from_slice(&(ROWS as i32).to_le_bytes());
        let freq: Vec<_> = (0..FFT / 2).map(|i| 316.0 + 3.0 * i as f64).collect();
        let delays = dispersion_delays(&freq, freq[0], DM);
        for (row, record) in bytes[256..].chunks_exact_mut(STRIDE).enumerate() {
            for (stamp, ns) in [
                (0, row as u64 * CADENCE_NS),
                (8, (row as u64 + 1) * CADENCE_NS),
            ] {
                let sec = 1_700_000_000 + (ns / 1_000_000_000) as i32;
                let nanos = (ns % 1_000_000_000) as u32;
                record[stamp..stamp + 4].copy_from_slice(&sec.to_le_bytes());
                record[stamp + 4..stamp + 8].copy_from_slice(&nanos.to_le_bytes());
            }
            record[112..116].copy_from_slice(&0.0038f32.to_le_bytes());
            let t = (row as f64 + 0.5) * 0.004;
            for (channel, (raw, &delay)) in
                record[128..].chunks_exact_mut(8).zip(&delays).enumerate()
            {
                let phase = ((t + delay - 0.1) / PERIOD + 0.5).rem_euclid(1.0) - 0.5;
                let pulse = 4.0 * (-0.5 * (phase / 0.035).powi(2)).exp();
                let noise = 0.07 * (row as f64 * 1.718 + channel as f64 * 2.345).sin();
                let re = (2.0 + pulse + noise) as f32;
                let im = (1.0 + 0.6 * pulse - noise) as f32;
                raw[..4].copy_from_slice(&re.to_le_bytes());
                raw[4..].copy_from_slice(&im.to_le_bytes());
            }
        }
        let directory = tempfile::tempdir()?;
        let input = directory.path().join("synthetic.cor");
        fs::write(&input, bytes)?;
        let args = KnownArgs {
            input,
            period: PERIOD,
            dm: Some(DM),
            bins: 32,
            skip: 0,
            length: 0,
            on_duty: 0.1,
            full_output: false,
        };
        let observation = Observation::load(&args.input, 0, 0)?;
        let band = DetectedBand::new(&observation.sectors, observation.frequencies.len());
        let series = band.dedisperse(&delays);
        let weights: Vec<_> = series
            .iter()
            .zip(&band.weights)
            .map(|(p, &w)| if p.1.is_finite() { w } else { 0.0 })
            .collect();
        let profile = fold_profile(&series, &weights, PERIOD, args.bins)?;
        let gate = determine_gating(&profile, args.on_duty);
        let window = valid_time_window(&series, &weights).unwrap();
        let diagnostics = DiagnosticsArgs {
            period_grid: Some("0.43325:0.44125:3".parse().unwrap()),
            dm_grid: Some("3:13:3".parse().unwrap()),
            noise_block_seconds: Some(2.0),
        };
        diagnostics.run(directory.path(), &args, &observation, &band, &gate, window)?;
        let grid = fs::read_to_string(directory.path().join("synthetic_gating_grid.csv"))?;
        let rows: Vec<Vec<f64>> = grid
            .lines()
            .skip(1)
            .map(|line| line.split(',').map(|v| v.parse().unwrap()).collect())
            .collect();
        assert_eq!(rows.len(), 9);
        let best = rows.iter().max_by(|a, b| a[5].total_cmp(&b[5])).unwrap();
        assert!((best[0] - PERIOD).abs() < 1e-12, "best grid trial {best:?}");
        assert_eq!(best[1], DM);
        assert!(best[5] > 50.0 && best[6] > 1.0 && best[7] > 0.5);
        let covariance = fs::read_to_string(
            directory
                .path()
                .join("synthetic_gating_grid_covariance.csv"),
        )?;
        assert!(covariance
            .lines()
            .any(|row| row.starts_with("band,,,diff_re,diff_im,9,")));
        let blocks =
            fs::read_to_string(directory.path().join("synthetic_gating_noise_blocks.csv"))?;
        assert_eq!(blocks.lines().skip(1).count(), 9);
        let estimated_dm =
            crate::unknown_pulsar::estimate_dm_at_period(&args, &observation, &band)?;
        assert!(
            (estimated_dm - DM).abs() < 0.5,
            "estimated DM {estimated_dm}"
        );
        Ok(())
    }
}

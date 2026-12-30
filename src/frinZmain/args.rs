use clap::{ArgAction, Command, CommandFactory, Parser};
use std::error::Error;
use std::io::{self, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::rfi::RfiMask;

use crate::header::{available_cor_sectors, parse_header};
use crate::input_support::read_input_prefix;

pub const DEFAULT_RATE_PADDING: u32 = 8;

#[derive(Clone, Copy)]
struct PrefixAliasSpec {
    arg_id: &'static str,
    base: &'static str,
    min_len: usize,
}

const PREFIX_ALIASES: &[PrefixAliasSpec] = &[
    PrefixAliasSpec {
        arg_id: "input",
        base: "input",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "phase_reference",
        base: "phase",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "phase_reference",
        base: "phase-reference",
        min_len: "phase-r".len(),
    },
    PrefixAliasSpec {
        arg_id: "length",
        base: "length",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "skip",
        base: "skip",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "loop_",
        base: "loop",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "stfft",
        base: "stfft",
        min_len: 3,
    },
    PrefixAliasSpec {
        arg_id: "plot",
        base: "plot",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "frequency",
        base: "frequency",
        min_len: 3,
    },
    PrefixAliasSpec {
        arg_id: "cor2bin",
        base: "cor2bin",
        min_len: "cor2b".len(),
    },
    PrefixAliasSpec {
        arg_id: "spectrum",
        base: "spectrum",
        min_len: 4,
    },
    PrefixAliasSpec {
        arg_id: "output",
        base: "output",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "rate_padding",
        base: "rate-padding",
        min_len: "rate-p".len(),
    },
    PrefixAliasSpec {
        arg_id: "cumulate",
        base: "cumulate",
        min_len: 2,
    },
    PrefixAliasSpec {
        arg_id: "add_plot",
        base: "add-plot",
        min_len: "add".len(),
    },
    PrefixAliasSpec {
        arg_id: "raw_visibility",
        base: "raw-visibility",
        min_len: 2,
    },
];

const EXPLICIT_ALIASES: &[(&str, &[&str])] = &[
    ("phase_reference", &["phsref"]),
    ("closure_phase", &["cp"]),
    ("cor2bin", &["c2b"]),
    ("delay_correct", &["delay", "delay-corr"]),
    ("rate_correct", &["rate", "rate-corr"]),
    ("acel_correct", &["acel", "acel-corr"]),
    ("jerk_correct", &["jerk", "jerk-corr"]),
    ("snap_correct", &["snap", "snap-corr"]),
    ("drange", &["delay-w", "delay-win"]),
    ("rrange", &["rate-w", "rate-win"]),
    ("in_beam", &["inbeam", "in-beam-vlbi"]),
    ("contamination_subtract", &["contamisubt"]),
    ("dynamic_spectrum", &["ds", "dynamic"]),
    ("bandpass", &["bp"]),
    ("bandpass_table", &["bptable"]),
    ("flagging", &["flag"]),
    ("allan_deviance", &["allan", "allan-dev"]),
    (
        "fringe_rate_map",
        &["frmap", "fringe-rate-mapping", "fringe-rate-mappging"],
    ),
    ("folding", &["fold"]),
    ("multi_sideband", &["msb"]),
];

fn with_aliases(mut command: Command) -> Command {
    command = command
        .next_line_help(false)
        .term_width(120)
        .max_term_width(120);
    for spec in PREFIX_ALIASES {
        command = add_prefix_aliases(command, spec);
    }
    for (arg_id, aliases) in EXPLICIT_ALIASES {
        command = command.mut_arg(*arg_id, |arg| arg.aliases(*aliases));
    }
    command
}

fn add_prefix_aliases(command: Command, spec: &PrefixAliasSpec) -> Command {
    let aliases = (spec.min_len..spec.base.len()).filter_map(|end| spec.base.get(..end));
    command.mut_arg(spec.arg_id, |arg| arg.aliases(aliases))
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "frinZ",
    version = env!("CARGO_PKG_VERSION"),
    author = "Masanori AKIMOTO  <masanori.akimoto.ac@gmail.com>",
    about = "fringe search for Yamaguchi Interferometer and Japanese VLBI Network",
    after_help = r#"(c) M.AKIMOTO with Gemini in 2025/08/04
github: https://github.com/M-AKIMOTOO/frinZrs
This program is licensed under the MIT License
see https://opensource.org/license/mit"#
)]
pub struct Args {
    /// Input .cor or yi-corr .mbcor file.
    #[arg(long)]
    pub input: Option<PathBuf>,

    /// Phase referencing (alias: --phsref); see --detail.
    #[arg(long, num_args = 3..=6, value_name = "ARGS")]
    pub phase_reference: Vec<String>,

    /// Closure phase from three baselines.
    #[arg(long = "closure-phase", num_args = 3, value_name = "FILE")]
    pub closure_phase: Option<Vec<String>>,

    /// Integration length [sectors].
    #[arg(long, default_value_t = 0)]
    pub length: i32,

    /// Skip from start [s].
    #[arg(long, default_value_t = 0)]
    pub skip: i32,

    /// Loop count.
    #[arg(long, default_value_t = 1)]
    pub loop_: i32,

    /// STFFT hop [sectors].
    #[arg(long, default_value_t = 0, value_name = "HOPS")]
    pub stfft: i32,

    /// RFI ranges (MIN,MAX), histogram, or an RFI mask NPZ file.
    #[arg(long, num_args = 1.., value_name = "MIN,MAX|NPZ")]
    pub rfi: Vec<String>,

    /// Internal Rayleigh tail count parsed from `--rfi histogram count:N`.
    #[arg(skip)]
    pub rayleigh_count: u64,

    /// Internal histogram bin count parsed from `--rfi histogram bins:N`.
    #[arg(skip)]
    pub histogram_bins: usize,

    /// Loaded NPZ mask used internally; not a command-line option.
    #[arg(skip)]
    pub rfi_npz_mask: Option<Arc<RfiMask>>,

    /// Plot figures.
    #[arg(long)]
    pub plot: bool,

    /// Export the native complex FFT grid and its coordinates as TSV.
    #[arg(long)]
    pub output_plane: bool,

    /// Measure noise on the native delay-rate plane for each integration.
    #[arg(long, requires = "input", conflicts_with_all = ["frequency", "in_beam", "inband",
        "imaging", "fringe_rate_map", "mkcor", "cor2bin", "raw_visibility", "uv",
        "maser", "folding", "uptimeplot", "multi_sideband", "contamination", "header"])]
    pub noise_stat: bool,

    /// Save the selected delay-rate or frequency-rate plane as a FITS image.
    #[arg(long)]
    pub fits: bool,

    /// Frequency-domain mode.
    #[arg(long)]
    pub frequency: bool,

    /// Save raw visibility BIN.
    #[arg(long)]
    pub cor2bin: bool,

    /// Write a phase-corrected .cor file.
    #[arg(long)]
    pub mkcor: bool,

    /// Save cross spectrum NPZ.
    #[arg(long)]
    pub spectrum: bool,

    /// Save text output.
    #[arg(long)]
    pub output: bool,

    /// Save NPZ sidecars.
    #[arg(long)]
    pub npz: bool,

    /// Delay correction [sample].
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub delay_correct: f32,

    /// Rate correction [Hz].
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub rate_correct: f32,

    /// Acceleration correction [Hz/s].
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub acel_correct: f32,

    /// Jerk correction [Hz/s^2].
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub jerk_correct: f32,

    /// Snap correction [Hz/s^3].
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub snap_correct: f32,

    /// Scan correction CSV.
    #[arg(long, value_name = "FILE")]
    pub scan_correct: Option<PathBuf>,

    /// YAMAGU34 autocorrelation file used to identify spike residual correction.
    #[arg(long = "spike34", aliases = ["spike34m", "spike34mcorr"], value_name = "YAMAGU34_AUTO.cor")]
    pub spike34m: Option<PathBuf>,

    /// Delay window.
    #[arg(
        long = "drange",
        num_args = 2,
        value_names = ["MIN", "MAX"],
        allow_negative_numbers = true
    )]
    pub drange: Vec<f32>,

    /// Rate window.
    #[arg(
        long = "rrange",
        num_args = 2,
        value_names = ["MIN", "MAX"],
        allow_negative_numbers = true
    )]
    pub rrange: Vec<f32>,

    /// Mask delay-rate rectangle.
    #[arg(
        long,
        num_args = 4,
        value_names = ["D1", "D2", "R1", "R2"],
        allow_negative_numbers = true
    )]
    pub mask: Vec<f32>,

    /// Frequency window [MHz].
    #[arg(long = "frange", num_args = 2, value_names = ["MIN", "MAX"])]
    pub frange: Vec<f32>,

    /// Plot FFT rows = next power of two × factor. Measurements and plane TSV use native rows.
    #[arg(long, default_value_t = DEFAULT_RATE_PADDING)]
    pub rate_padding: u32,

    /// Cumulate length [s].
    #[arg(long, default_value_t = 0)]
    pub cumulate: i32,

    /// Plot time series.
    #[arg(long)]
    pub add_plot: bool,

    /// WWZ time-frequency analysis.
    #[arg(long)]
    pub wwz: bool,

    /// Print header.
    #[arg(long)]
    pub header: bool,

    /// Rebin FFT channels.
    #[arg(long, value_name = "POINTS")]
    pub fft_rebin: Option<i32>,

    /// Center of the first channel in units of the effective channel spacing.
    #[arg(skip)]
    pub channel_origin_bins: f64,

    /// In-band width [MHz]. Without --search, use the zero-delay/rate cell.
    #[arg(long, value_name = "MHz")]
    pub inband: Option<u32>,

    /// Fringe search mode.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "peak",
        value_name = "MODE",
        value_parser = ["peak", "deep", "deep2", "coherent", "group-delay", "fringe", "rate", "acel"],
        action = ArgAction::Append
    )]
    pub search: Vec<String>,

    /// In-beam VLBI workflow.
    #[arg(long = "in-beam")]
    pub in_beam: bool,

    /// Fit an isolated point near the specified east/north offsets, without a fringe search.
    #[arg(long, num_args = 2, value_names = ["L_MAS", "M_MAS"], allow_negative_numbers = true)]
    pub measure_point: Vec<f64>,

    /// Simultaneous, independently correlated, on-centre point calibrator.
    #[arg(long, requires = "measure_point")]
    pub reference_cor: Option<PathBuf>,

    /// Restrict the point fit to one native, zero-based spectral channel.
    #[arg(long, requires = "measure_point")]
    pub point_channel: Option<usize>,

    /// Number of contiguous groups for the delete-one-block jackknife.
    #[arg(long, default_value_t = 12, requires = "measure_point")]
    pub point_blocks: usize,

    /// Search iterations.
    #[arg(long, default_value_t = 5)]
    pub iter: u32,

    /// Dynamic spectrum.
    #[arg(long)]
    pub dynamic_spectrum: bool,

    /// Bandpass table.
    #[arg(long)]
    pub bandpass: Option<PathBuf>,

    /// Analyze contamination-removal handoff data for flux.
    #[arg(long, num_args = 0.., value_name = "KEY:VALUE")]
    pub contamination: Option<Vec<String>>,

    /// Apply a flux compact correction table in copy-on-write memory while analyzing --input.
    #[arg(long = "contamination-subtract", value_name = "MODEL_NPZ")]
    pub contamination_subtract: Option<PathBuf>,

    /// Normalize by ACF.
    #[arg(long = "norm-acf")]
    pub norm_acf: bool,

    /// Save bandpass table NPZ.
    #[arg(long)]
    pub bandpass_table: bool,

    /// CPU cores.
    #[arg(long, default_value_t = 0)]
    pub cpu: u32,

    /// Flag data.
    #[arg(long, num_args = 1.., value_name = "SPEC")]
    pub flagging: Vec<String>,

    /// Allan deviation.
    #[arg(long)]
    pub allan_deviance: bool,

    /// Raw visibility plots.
    #[arg(long)]
    pub raw_visibility: bool,

    /// UV coverage.
    #[arg(long, num_args = 0..=1, default_missing_value = "1")]
    pub uv: Option<i32>,

    #[arg(long, num_args = 0.., value_name = "KEY")]
    pub fringe_rate_map: Option<Vec<String>>,

    /// Maser analysis.
    #[arg(long, num_args = 1.., value_name = "KEY")]
    pub maser: Vec<String>,

    /// Pulse folding.
    #[arg(long, num_args = 1.., value_name = "KEY")]
    pub folding: Vec<String>,

    /// Multi-sideband analysis.
    #[arg(long, num_args = 6, value_name = "ARGS", allow_negative_numbers = true)]
    pub multi_sideband: Vec<String>,

    /// Antenna uptime.
    #[arg(long)]
    pub uptimeplot: bool,

    /// Earth-rotation imaging.
    #[arg(long, num_args = 0.., value_name = "KEY")]
    pub imaging: Option<Vec<String>>,

    /// Detailed help.
    #[arg(long)]
    pub detail: bool,

    /// Show command history (optionally limit the number of entries).
    #[arg(long, num_args = 0..=1, default_missing_value = "0", value_name = "N")]
    pub history: Option<usize>,
}

impl Args {
    pub fn command_with_aliases() -> Command {
        with_aliases(Self::command())
    }

    pub fn primary_search_mode(&self) -> Option<&str> {
        self.search
            .iter()
            .find(|mode| {
                matches!(
                    mode.as_str(),
                    "peak" | "deep" | "deep2" | "coherent" | "group-delay" | "fringe"
                )
            })
            .map(|s| s.as_str())
    }

    pub(crate) fn fringe_search(&self) -> bool {
        self.primary_search_mode() == Some("fringe")
    }

    pub(crate) fn frequency_peak_search(&self) -> bool {
        self.frequency && self.primary_search_mode() == Some("peak")
    }

    pub(crate) fn search_reference_frequency(&self, observing_frequency: f64) -> f64 {
        if self.fringe_search() || self.frequency_peak_search() {
            // NICT fringe applies one rate rotation to the whole spectrum.
            0.0
        } else {
            observing_frequency
        }
    }

    pub fn validate_runtime(&self) -> Result<(), String> {
        if self.noise_stat
            && self
                .search
                .iter()
                .any(|m| matches!(m.as_str(), "acel" | "rate"))
        {
            return Err("--noise-stat requires a delay-rate plane for each integration".into());
        }
        let maps =
            usize::from(self.imaging.is_some()) + usize::from(self.fringe_rate_map.is_some());
        if maps > 1 || (maps > 0 && (self.in_beam || self.contamination.is_some())) {
            return Err("Run --imaging, --frmap, --in-beam and --contamination separately. Use --contamination-subtract to apply an existing model.".into());
        }
        if !self.measure_point.is_empty() {
            if maps + usize::from(self.in_beam) != 1 || self.input.is_none() {
                return Err(
                    "--measure-point requires --input and one of --imaging, --frmap or --in-beam"
                        .into(),
                );
            }
            if self.in_beam && self.reference_cor.is_none() {
                return Err(
                    "--in-beam --measure-point requires a simultaneous --reference-cor".into(),
                );
            }
            if self.measure_point.len() != 2 || !self.measure_point.iter().all(|x| x.is_finite()) {
                return Err("Expected two finite offsets in mas".into());
            }
            if !(4..=64).contains(&self.point_blocks) {
                return Err("--point-blocks must be between 4 and 64".into());
            }
        }
        if self.frequency && self.fringe_search() {
            return Err(
                "--search fringe operates on the delay-rate plane; omit --frequency".into(),
            );
        }
        if self.frequency && self.primary_search_mode() == Some("group-delay") {
            return Err(
                "--search group-delay measures the full-band delay in delay-rate mode".into(),
            );
        }
        if self.length < 0 {
            return Err("--length must be zero or greater".to_string());
        }
        if self.skip < 0 {
            return Err("--skip must be zero or greater".to_string());
        }
        if self.loop_ < 1 {
            return Err("--loop must be at least 1".to_string());
        }
        if self.stfft < 0 {
            return Err("--stfft must be zero or greater".to_string());
        }
        if self.cumulate < 0 {
            return Err("--cumulate must be zero or greater".to_string());
        }
        if self.fft_rebin.is_some_and(|value| value <= 0) {
            return Err("--fft-rebin must be greater than zero".to_string());
        }
        if self.inband == Some(0) {
            return Err("--inband must be greater than zero".to_string());
        }
        if !matches!(self.rate_padding, 1 | 2 | 4 | 8) {
            return Err("--rate-padding must be one of 1, 2, 4, or 8".to_string());
        }

        let scalar_values = [
            ("--delay", self.delay_correct),
            ("--rate", self.rate_correct),
            ("--acel", self.acel_correct),
            ("--jerk", self.jerk_correct),
            ("--snap", self.snap_correct),
        ];
        for (name, value) in scalar_values {
            if !value.is_finite() {
                return Err(format!("{name} must be finite"));
            }
        }
        for (name, values) in [
            ("--drange", self.drange.as_slice()),
            ("--rrange", self.rrange.as_slice()),
            ("--mask", self.mask.as_slice()),
            ("--frange", self.frange.as_slice()),
        ] {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(format!("{name} values must be finite"));
            }
        }
        Ok(())
    }
}

impl Default for Args {
    fn default() -> Self {
        Self {
            input: None,
            phase_reference: Vec::new(),
            closure_phase: None,
            length: 0,
            skip: 0,
            loop_: 1,
            stfft: 0,
            rfi: Vec::new(),
            rayleigh_count: 1,
            histogram_bins: 256,
            rfi_npz_mask: None,
            plot: false,
            output_plane: false,
            noise_stat: false,
            fits: false,
            frequency: false,
            cor2bin: false,
            mkcor: false,
            spectrum: false,
            output: false,
            npz: false,
            delay_correct: 0.0,
            rate_correct: 0.0,
            acel_correct: 0.0,
            jerk_correct: 0.0,
            snap_correct: 0.0,
            scan_correct: None,
            drange: Vec::new(),
            rrange: Vec::new(),
            mask: Vec::new(),
            frange: Vec::new(),
            rate_padding: DEFAULT_RATE_PADDING,
            cumulate: 0,
            add_plot: false,
            wwz: false,
            header: false,
            fft_rebin: None,
            channel_origin_bins: 0.0,
            inband: None,
            search: Vec::new(),
            in_beam: false,
            measure_point: Vec::new(),
            point_channel: None,
            reference_cor: None,
            point_blocks: 12,
            iter: 5,
            dynamic_spectrum: false,
            bandpass: None,
            contamination: None,
            contamination_subtract: None,
            spike34m: None,
            norm_acf: false,
            bandpass_table: false,
            cpu: 0,
            flagging: Vec::new(),
            allan_deviance: false,
            raw_visibility: false,
            uv: None,
            fringe_rate_map: None,
            maser: Vec::new(),
            folding: Vec::new(),
            multi_sideband: Vec::new(),
            uptimeplot: false,
            imaging: None,
            detail: false,
            history: None,
        }
    }
}

fn estimate_required_memory_bytes(
    fft_point: u64,
    sector_count: u64,
    rate_padding: u64,
) -> io::Result<u64> {
    let padded_sectors = sector_count.checked_next_power_of_two().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "sector count is too large for memory estimation",
        )
    })?;
    4u64.checked_mul(fft_point)
        .and_then(|bytes| bytes.checked_mul(padded_sectors))
        .and_then(|bytes| bytes.checked_mul(rate_padding))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "memory estimate overflow"))
}

pub fn check_memory_usage(args: &Args, input_path: &Path) -> Result<bool, Box<dyn Error>> {
    let buffer = read_input_prefix(input_path, 256)?;
    let mut cursor = Cursor::new(buffer.as_slice());
    let header = parse_header(&mut cursor)?;

    let fft_point = header.fft_point as u64;
    // A live `.cor` writer publishes the final sector count in the header
    // before all payload sectors have arrived.  Estimate memory from the
    // complete sectors physically present so a partial file is not rejected
    // or needlessly treated as a full observation.
    let pp = if input_path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zst"))
    {
        header.number_of_sector.max(0) as u64
    } else {
        let file_len = usize::try_from(std::fs::metadata(input_path)?.len()).unwrap_or(usize::MAX);
        available_cor_sectors(&header, file_len)?.max(0) as u64
    };
    let rate_padding = args.rate_padding as u64;

    let required_memory = estimate_required_memory_bytes(fft_point, pp, rate_padding)?;

    let mem_info = sys_info::mem_info()?;
    let total_ram = mem_info.total * 1024; // Convert KB to Bytes
    let quarter_ram = total_ram / 4;

    if required_memory > quarter_ram {
        println!(
            "Warning: The estimated memory usage ({:.2} GB) exceeds 25% of your system RAM ({:.2} GB).",
            required_memory as f64 / 1_073_741_824.0,
            total_ram as f64 / 1_073_741_824.0
        );
        print!("Do you want to continue? (y/n): ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;

        if input.trim().to_lowercase() != "y" {
            println!("Aborting.");
            return Ok(false);
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::{estimate_required_memory_bytes, Args};

    #[test]
    fn runtime_validation_rejects_invalid_dimensions_and_nonfinite_values() {
        let mut args = Args::default();
        assert!(args.validate_runtime().is_ok());

        args.length = -1;
        assert!(args.validate_runtime().unwrap_err().contains("--length"));
        args.length = 0;

        args.loop_ = 0;
        assert!(args.validate_runtime().unwrap_err().contains("--loop"));
        args.loop_ = 1;

        args.rate_correct = f32::NAN;
        assert!(args.validate_runtime().unwrap_err().contains("--rate"));
        args.rate_correct = 0.0;

        args.rrange = vec![0.0, f32::INFINITY];
        assert!(args.validate_runtime().unwrap_err().contains("--rrange"));
    }

    #[test]
    fn memory_estimate_uses_checked_arithmetic() {
        assert_eq!(
            estimate_required_memory_bytes(8192, 120, 4).unwrap(),
            4 * 8192 * 128 * 4
        );
        assert!(estimate_required_memory_bytes(u64::MAX, 2, 8).is_err());
    }
}

#[cfg(test)]
#[test]
fn all_cli_aliases_resolve_to_the_original_option() {
    let mut command = Args::command_with_aliases();
    command.build();
    let mut names = std::collections::HashMap::new();
    for arg in command.get_arguments() {
        for name in arg
            .get_long_and_visible_aliases()
            .unwrap_or_default()
            .into_iter()
            .chain(arg.get_all_aliases().unwrap_or_default())
        {
            if let Some(previous) = names.insert(name, arg.get_id().as_str()) {
                assert_eq!(previous, arg.get_id().as_str(), "--{name}");
            }
        }
    }
    for spec in PREFIX_ALIASES {
        for end in spec.min_len..spec.base.len() {
            if let Some(alias) = spec.base.get(..end) {
                assert_eq!(names.get(alias), Some(&spec.arg_id), "--{alias}");
            }
        }
    }
    for (id, aliases) in EXPLICIT_ALIASES {
        for alias in *aliases {
            assert_eq!(names.get(alias), Some(id), "--{alias}");
        }
    }
}

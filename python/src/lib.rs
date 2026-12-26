// Execute the very same CLI parser and dispatch as the binary. Its exit()
// paths are isolated in a child Python process by frinZrs.run().
#[allow(dead_code)]
#[path = "../../src/frinZmain/main.rs"]
mod cli;

use frinZ::{
    analysis::AnalysisResults, api::C32, CorData, CorHeader, CorReadOptions, FringeSearchOutput,
    LibraryOptions, PhaseCorrection, SearchMode,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::path::PathBuf;

macro_rules! fields {
    ($obj:expr, $src:ident, $($field:ident),+ $(,)?) => {
        $($obj.setattr(stringify!($field), $src.$field)?;)+
    };
}

macro_rules! extract_fields {
    ($ty:ident, $src:ident, $($field:ident),+ $(,)?) => {
        $ty { $($field: $src.getattr(stringify!($field))?.extract()?,)+ }
    };
}

fn read_options(obj: &Bound<PyAny>) -> PyResult<CorReadOptions> {
    Ok(extract_fields!(
        CorReadOptions,
        obj,
        length,
        skip,
        loop_index,
        is_cumulate,
        pp_flag_ranges
    ))
}

fn correction(obj: &Bound<PyAny>) -> PyResult<PhaseCorrection> {
    Ok(extract_fields!(
        PhaseCorrection,
        obj,
        delay_samples,
        rate_hz,
        acceleration_hz_per_s,
        jerk_hz_per_s2,
        snap_hz_per_s3,
        start_time_offset_sec
    ))
}

fn options(obj: &Bound<PyAny>) -> PyResult<LibraryOptions> {
    let mode: Option<String> = obj.getattr("search_mode")?.extract()?;
    let search_mode = match mode.as_deref() {
        None => None,
        Some("fringe") => Some(SearchMode::Fringe),
        Some("peak") => Some(SearchMode::Peak),
        Some("deep") => Some(SearchMode::Deep),
        Some("coherent") => Some(SearchMode::Coherent),
        Some("group-delay") => Some(SearchMode::GroupDelay),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown search mode: {other}"
            )))
        }
    };
    Ok(LibraryOptions {
        search_mode,
        correction: correction(&obj.getattr("correction")?)?,
        rfi_channel_ranges: obj.getattr("rfi_channel_ranges")?.extract()?,
        delay_window: obj.getattr("delay_window")?.extract()?,
        rate_window: obj.getattr("rate_window")?.extract()?,
        delay_rate_mask: obj.getattr("delay_rate_mask")?.extract()?,
        frequency_window_mhz: obj.getattr("frequency_window_mhz")?.extract()?,
        rate_padding: obj.getattr("rate_padding")?.extract()?,
        iter: obj.getattr("iter")?.extract()?,
        cpu: obj.getattr("cpu")?.extract()?,
        bandpass: obj.getattr("bandpass")?.extract()?,
    })
}

macro_rules! header_fields {
    ($($name:ident),+) => {
        fn header(py: Python, h: CorHeader) -> PyResult<Bound<PyAny>> {
            let obj = py.import("frinZrs")?.getattr("CorHeader")?.call0()?;
            fields!(obj, h, $($name),+);
            Ok(obj)
        }
        fn extract_header(obj: &Bound<PyAny>) -> PyResult<CorHeader> {
            Ok(extract_fields!(CorHeader, obj, $($name),+))
        }
    };
}
header_fields!(
    magic_word,
    header_version,
    software_version,
    sampling_speed,
    observing_frequency,
    fft_point,
    number_of_sector,
    station1_name,
    station1_code,
    station1_position,
    station2_name,
    station2_code,
    station2_position,
    source_name,
    source_position_ra,
    source_position_dec,
    station1_clock_delay,
    station1_clock_rate,
    station1_clock_acel,
    station1_clock_jerk,
    station1_clock_snap,
    station2_clock_delay,
    station2_clock_rate,
    station2_clock_acel,
    station2_clock_jerk,
    station2_clock_snap
);

// The CLI uses the last sector's integration time for a window, and the first
// sector's recorded interval for fringe mode. Either can change during a scan.
#[derive(Clone, Copy)]
struct Timing {
    integration: f32,
    fringe_interval: Option<f32>,
}

// Keep exact Rust timestamps and validated metadata. NumPy owns the samples.
// Snapshot them before releasing the GIL so concurrent Python edits are safe.
#[pyclass(name = "CorData", module = "frinZrs")]
struct Data {
    metadata: CorData,
    times: Vec<f64>,
    timing: Vec<Timing>,
    #[pyo3(get)]
    visibility: Py<PyArray2<C32>>,
}

impl Data {
    fn new(py: Python, data: CorData) -> PyResult<Self> {
        let times = (0..data.sectors_read)
            .map(|i| f64::from(i) * f64::from(data.effective_integ_time))
            .collect();
        let timing = vec![
            Timing {
                integration: data.effective_integ_time,
                fringe_interval: None
            };
            data.sectors_read as usize
        ];
        Self::with_times(py, data, times, timing)
    }

    fn with_times(
        py: Python,
        mut data: CorData,
        times: Vec<f64>,
        timing: Vec<Timing>,
    ) -> PyResult<Self> {
        let samples = std::mem::take(&mut data.visibility);
        let visibility = samples
            .into_pyarray(py)
            .reshape([
                data.sectors_read as usize,
                data.header.fft_point as usize / 2,
            ])?
            .unbind();
        Ok(Self {
            metadata: data,
            times,
            timing,
            visibility,
        })
    }

    fn snapshot(&self, py: Python) -> PyResult<CorData> {
        self.snapshot_rows(py, 0, self.times.len())
    }

    fn snapshot_rows(&self, py: Python, skip: usize, end: usize) -> PyResult<CorData> {
        let rows = self.times.len();
        if skip >= end || end > rows {
            return Err(PyValueError::new_err("window outside available sectors"));
        }
        let mut data = self.metadata.clone();
        let channels = data.header.fft_point as usize / 2;
        let values = self
            .visibility
            .bind(py)
            .as_any()
            .downcast::<PyArray2<C32>>()?;
        if !values.is_c_contiguous() || values.shape() != [rows, channels] {
            return Err(PyValueError::new_err("visibility shape changed"));
        }
        data.visibility =
            values.try_readonly()?.as_slice()?[skip * channels..end * channels].to_vec();
        let dt = (self.times[skip] - self.times[0]) * 1e9;
        data.obs_time = data
            .obs_time
            .checked_add_signed(chrono::TimeDelta::nanoseconds(dt.round() as i64))
            .ok_or_else(|| PyValueError::new_err("window timestamp out of range"))?;
        data.first_sector += skip as i32;
        data.sectors_read = (end - skip) as i32;
        data.effective_integ_time = self.timing[end - 1].integration;
        Ok(data)
    }
}

#[pymethods]
impl Data {
    #[new]
    #[pyo3(signature=(header, visibility, obs_time, effective_integ_time, first_sector=0))]
    fn from_array(
        py: Python,
        header: &Bound<PyAny>,
        visibility: numpy::PyReadonlyArray2<C32>,
        obs_time: &Bound<PyAny>,
        effective_integ_time: f32,
        first_sector: i32,
    ) -> PyResult<Self> {
        let mut header = extract_header(header)?;
        let sectors_read = i32::try_from(visibility.shape()[0])?;
        if sectors_read == 0
            || header.fft_point < 4
            || header.fft_point % 4 != 0
            || visibility.shape()[1] != header.fft_point as usize / 2
        {
            return Err(PyValueError::new_err("expected nonempty (sectors, fft_point / 2) visibility with fft_point a multiple of four"));
        }
        if header.sampling_speed <= 0
            || !header.observing_frequency.is_finite()
            || header.observing_frequency < 0.0
            || !effective_integ_time.is_finite()
            || effective_integ_time <= 0.0
            || first_sector < 0
        {
            return Err(PyValueError::new_err(
                "invalid sampling, frequency, integration time or first sector",
            ));
        }
        let end = first_sector
            .checked_add(sectors_read)
            .ok_or_else(|| PyValueError::new_err("sector overflow"))?;
        if header.number_of_sector == 0 {
            header.number_of_sector = end;
        }
        Self::new(
            py,
            CorData {
                header,
                visibility: visibility.as_array().iter().copied().collect(),
                obs_time: obs_time.extract()?,
                effective_integ_time,
                first_sector,
                sectors_read,
            },
        )
    }

    fn _window(&self, py: Python, skip: usize, length: usize) -> PyResult<Self> {
        let rows = self.times.len();
        if skip >= rows {
            return Err(PyValueError::new_err("skip exceeds available sectors"));
        }
        let end = if length == 0 {
            rows
        } else {
            skip.saturating_add(length).min(rows)
        };
        let data = self.snapshot_rows(py, skip, end)?;
        Self::with_times(
            py,
            data,
            self.times[skip..end].to_vec(),
            self.timing[skip..end].to_vec(),
        )
    }

    fn __repr__(&self) -> String {
        let d = &self.metadata;
        format!(
            "CorData({:?}, {} × {}, {} s/sector)",
            d.header.source_name,
            d.sectors_read,
            d.header.fft_point / 2,
            d.effective_integ_time
        )
    }
    #[getter]
    fn times(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.times.clone().into_pyarray(py).unbind()
    }
    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        header(py, self.metadata.header.clone())
    }
    #[getter]
    fn obs_time<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.metadata.obs_time.into_pyobject(py)?.into_any())
    }
    #[getter]
    fn effective_integ_time(&self) -> f32 {
        self.metadata.effective_integ_time
    }
    #[getter]
    fn first_sector(&self) -> i32 {
        self.metadata.first_sector
    }
    #[getter]
    fn sectors_read(&self) -> i32 {
        self.metadata.sectors_read
    }
}

fn decode(
    bytes: &[u8],
    opts: &CorReadOptions,
) -> std::io::Result<(CorData, Vec<f64>, Vec<Timing>)> {
    let data = frinZ::read_cor_bytes(bytes, opts)?;
    let first = data.first_sector as usize;
    let times = frinZ::read::read_sector_time_offsets(
        bytes,
        &data.header,
        first,
        data.sectors_read as usize,
    )?;
    let mut cursor = std::io::Cursor::new(bytes);
    let mut timing = Vec::with_capacity(times.len());
    for i in first..first + times.len() {
        let (_, integration) =
            frinZ::read::read_sector_metadata(&mut cursor, &data.header, i as i32)?;
        let fringe_interval = frinZ::read::fringe_sector_interval(bytes, &data.header, i)?;
        timing.push(Timing {
            integration,
            fringe_interval,
        });
    }
    Ok((data, times, timing))
}

#[pyfunction]
fn read_cor(py: Python, path: PathBuf, opts: &Bound<PyAny>) -> PyResult<Data> {
    let opts = read_options(opts)?;
    let (data, times, timing) = py.allow_threads(|| {
        let bytes = frinZ::input_support::open_input_data(&path)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        decode(bytes.as_slice(), &opts)
    })?;
    Data::with_times(py, data, times, timing)
}

#[pyfunction]
fn read_cor_bytes(py: Python, payload: &[u8], opts: &Bound<PyAny>) -> PyResult<Data> {
    let opts = read_options(opts)?;
    let (data, times, timing) = py.allow_threads(|| decode(payload, &opts))?;
    Data::with_times(py, data, times, timing)
}

#[pyfunction]
fn read_header(py: Python, path: PathBuf) -> PyResult<Bound<PyAny>> {
    let bytes = frinZ::input_support::read_input_prefix(&path, 256).map_err(invalid)?;
    header(
        py,
        frinZ::header::parse_header(&mut std::io::Cursor::new(&bytes))?,
    )
}

#[pyfunction]
fn read_bandpass(py: Python, path: PathBuf) -> PyResult<Bound<PyArray1<C32>>> {
    Ok(py
        .allow_threads(|| frinZ::read_bandpass(path))?
        .into_pyarray(py))
}

#[pyfunction]
fn apply_delay_rate_correction(py: Python, data: &Data, correction: &Bound<PyAny>) -> PyResult<()> {
    let correction = self::correction(correction)?;
    let mut snapshot = data.snapshot(py)?;
    frinZ::apply_delay_rate_correction(&mut snapshot, correction);
    data.visibility
        .bind(py)
        .try_readwrite()?
        .as_slice_mut()?
        .copy_from_slice(&snapshot.visibility);
    Ok(())
}

fn analysis(py: Python, a: AnalysisResults) -> PyResult<Bound<PyAny>> {
    let obj = py.import("frinZrs")?.getattr("AnalysisResults")?.call0()?;
    obj.setattr("_fit", a.fitted_delay_rate().ok())?;
    obj.setattr("group_delay_error", a.group_delay.and_then(Result::err))?;
    let estimate = if let Some(Ok(g)) = a.group_delay {
        let fit = py.import("types")?.getattr("SimpleNamespace")?.call0()?;
        fields!(
            fit,
            g,
            delay_samples,
            delay_seconds,
            sigma_seconds,
            rate_hz,
            rate_fitted,
            snr_quadrature,
            bandwidth_rms_hz,
            ambiguity_seconds,
            visibilities
        );
        Some(fit)
    } else {
        None
    };
    obj.setattr("group_delay", estimate)?;
    fields!(
        obj,
        a,
        yyyydddhhmmss1,
        source_name,
        length_f32,
        ant1_az,
        ant1_el,
        ant1_hgt,
        ant2_az,
        ant2_el,
        ant2_hgt,
        mjd,
        delay_peak_complex,
        delay_max_amp,
        delay_phase,
        delay_snr,
        delay_noise,
        residual_delay,
        corrected_delay,
        delay_offset,
        freq_max_amp,
        freq_phase,
        freq_freq,
        freq_snr,
        freq_noise,
        freq_max_freq,
        residual_rate,
        corrected_rate,
        rate_offset,
        corrected_acel,
        corrected_jerk,
        corrected_snap,
        l_coord,
        m_coord
    );
    macro_rules! arrays {
        ($($name:ident),+) => {
            $(obj.setattr(stringify!($name), a.$name.into_pyarray(py))?;)+
        };
    }
    arrays!(
        delay_range,
        visibility,
        delay_rate,
        freq_rate,
        freq_rate_spectrum,
        freq_range,
        rate_range
    );
    Ok(obj)
}

fn output(py: Python, result: FringeSearchOutput) -> PyResult<Bound<PyAny>> {
    let obj = py
        .import("frinZrs")?
        .getattr("FringeSearchOutput")?
        .call0()?;
    fields!(obj, result, obs_time, length_sectors, effective_integ_time);
    obj.setattr("header", header(py, result.header)?)?;
    obj.setattr("analysis", analysis(py, result.analysis)?)?;
    obj.setattr("delay_rate_plane", result.delay_rate_plane.into_pyarray(py))?;
    obj.setattr(
        "freq_rate_plane",
        result.freq_rate_plane.map(|a| a.into_pyarray(py)),
    )?;
    Ok(obj)
}

fn invalid(err: Box<dyn std::error::Error>) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyfunction]
fn search_cor_bytes<'py>(
    py: Python<'py>,
    payload: &[u8],
    read: &Bound<PyAny>,
    opts: &Bound<PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let read = read_options(read)?;
    let opts = options(opts)?;
    output(
        py,
        py.allow_threads(|| frinZ::search_cor_bytes(payload, &read, &opts).map_err(invalid))?,
    )
}

#[pyfunction(signature=(data, opts, kind, times=None))]
fn analyze<'py>(
    py: Python<'py>,
    data: &Data,
    opts: &Bound<PyAny>,
    kind: &str,
    times: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = options(opts)?;
    let data = data.snapshot(py)?;
    if kind == "spectrum" {
        let result =
            py.allow_threads(|| frinZ::frequency_spectrum(&data, &opts).map_err(invalid))?;
        let obj = py
            .import("frinZrs")?
            .getattr("FrequencySpectrum")?
            .call0()?;
        obj.setattr("header", header(py, result.header)?)?;
        obj.setattr("obs_time", result.obs_time)?;
        obj.setattr("analysis", analysis(py, result.analysis)?)?;
        obj.setattr("frequency_mhz", result.frequency_mhz.into_pyarray(py))?;
        obj.setattr("spectrum", result.spectrum.into_pyarray(py))?;
        return Ok(obj);
    }
    let result = py.allow_threads(|| {
        match kind {
            "delay" => frinZ::delay_search(&data, &opts),
            "fringe" => frinZ::fringe_search(&data, &opts),
            "times" => {
                frinZ::delay_search_at_times(&data, &opts, times.as_deref().unwrap_or_default())
            }
            _ => return Err(PyValueError::new_err("unknown analysis")),
        }
        .map_err(invalid)
    })?;
    output(py, result)
}

#[pyfunction]
#[pyo3(signature = (data, opts, product, save=None, times=None, window=None))]
fn scan<'py>(
    py: Python<'py>,
    data: &Data,
    opts: &Bound<PyAny>,
    product: &str,
    save: Option<PathBuf>,
    times: Option<Vec<f64>>,
    window: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = options(opts)?;
    let (start, end) = window.unwrap_or((0, data.times.len()));
    let mut input = data.snapshot_rows(py, start, end)?;
    if opts.search_mode == Some(SearchMode::Fringe) {
        input.effective_integ_time = data.timing[start]
            .fringe_interval
            .unwrap_or(input.effective_integ_time);
    }
    let epochs = times.as_deref().unwrap_or(&data.times[start..end]);
    let result = py.allow_threads(|| {
        let result = frinZ::api::analyze_scan(&input, &opts, epochs, product != "search")
            .map_err(invalid)?;
        if let Some(path) = save {
            frinZ::processing::save_spectrum_npz(
                &path,
                product,
                &result.analysis,
                input.header.fft_point as u32,
                input.header.number_of_sector as u32,
            )
            .map_err(invalid)?;
        }
        Ok::<_, PyErr>(result)
    })?;
    if product == "search" {
        return output(py, result);
    }
    let obj = py
        .import("frinZrs")?
        .getattr("FrequencySpectrum")?
        .call0()?;
    obj.setattr("header", header(py, result.header)?)?;
    obj.setattr("obs_time", result.obs_time)?;
    let a = analysis(py, result.analysis)?;
    obj.setattr("frequency_mhz", a.getattr("freq_range")?)?;
    obj.setattr("spectrum", a.getattr("freq_rate_spectrum")?)?;
    obj.setattr("analysis", a)?;
    Ok(obj)
}

#[pyfunction]
fn timecorr(py: Python, data: &Data, params: &Bound<PyAny>) -> PyResult<Data> {
    let corr = correction(params)?;
    let mut input = data.snapshot(py)?;
    py.allow_threads(|| frinZ::api::correct_scan(&mut input, corr, &data.times))
        .map_err(PyValueError::new_err)?;
    Data::with_times(py, input, data.times.clone(), data.timing.clone())
}

#[pyfunction]
fn bandpass(py: Python, data: &Data, table: Vec<C32>) -> PyResult<Data> {
    let mut input = data.snapshot(py)?;
    let channels = input.header.fft_point as usize / 2;
    if table.len() != channels {
        return Err(PyValueError::new_err(format!(
            "expected {channels} bandpass channels"
        )));
    }
    input.visibility = py.allow_threads(|| {
        let mut array = numpy::ndarray::Array2::from_shape_vec(
            (input.sectors_read as usize, channels),
            input.visibility,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .reversed_axes();
        frinZ::bandpass::apply_bandpass_correction(&mut array, &table);
        Ok::<_, PyErr>(array.into_raw_vec_and_offset().0)
    })?;
    Data::with_times(py, input, data.times.clone(), data.timing.clone())
}

#[pyfunction]
fn rfi_ranges(
    ranges: Vec<String>,
    sampling_speed: i32,
    fft_point: i32,
) -> PyResult<Vec<(usize, usize)>> {
    let bw = sampling_speed as f32 / 2.0 / 1_000_000.0;
    Ok(frinZ::rfi::parse_rfi_ranges(
        &ranges,
        bw / fft_point as f32 * 2.0,
    )?)
}

#[pyfunction(signature=(mode=None))]
fn default_iterations(mode: Option<String>) -> u32 {
    let mut args = frinZ::args::Args {
        search: mode.into_iter().collect(),
        ..Default::default()
    };
    cli::apply_runtime_defaults(&mut args, false, false);
    args.iter
}

#[pyfunction]
fn cli_main(args: Vec<String>) -> PyResult<()> {
    cli::run(args).map_err(invalid)
}

#[pymodule]
fn _native(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("DEFAULT_RATE_PADDING", frinZ::args::DEFAULT_RATE_PADDING)?;
    m.add_class::<Data>()?;
    m.add_function(wrap_pyfunction!(default_iterations, m)?)?;
    m.add_function(wrap_pyfunction!(read_header, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(timecorr, m)?)?;
    m.add_function(wrap_pyfunction!(bandpass, m)?)?;
    m.add_function(wrap_pyfunction!(rfi_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;
    m.add_function(wrap_pyfunction!(read_cor, m)?)?;
    m.add_function(wrap_pyfunction!(read_cor_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(read_bandpass, m)?)?;
    m.add_function(wrap_pyfunction!(apply_delay_rate_correction, m)?)?;
    m.add_function(wrap_pyfunction!(search_cor_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    Ok(())
}

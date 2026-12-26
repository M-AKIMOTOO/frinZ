"""In-memory VLBI analysis using the frinZ Rust library."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import _native


class SearchMode(str, Enum):
    Peak = "peak"
    Deep = "deep"
    Coherent = "coherent"
    GroupDelay = "group-delay"
    Fringe = "fringe"


@dataclass
class CorHeader:
    magic_word: bytes = bytes.fromhex("83 f9 a2 3e")
    header_version: int = 0
    software_version: int = 0
    sampling_speed: int = 0
    observing_frequency: float = 0.0
    fft_point: int = 0
    number_of_sector: int = 0
    station1_name: str = ""
    station1_code: str = ""
    station1_position: tuple[float, float, float] = (0, 0, 0)
    station2_name: str = ""
    station2_code: str = ""
    station2_position: tuple[float, float, float] = (0, 0, 0)
    source_name: str = ""
    source_position_ra: float = 0.0
    source_position_dec: float = 0.0
    station1_clock_delay: float = 0.0
    station1_clock_rate: float = 0.0
    station1_clock_acel: float = 0.0
    station1_clock_jerk: float = 0.0
    station1_clock_snap: float = 0.0
    station2_clock_delay: float = 0.0
    station2_clock_rate: float = 0.0
    station2_clock_acel: float = 0.0
    station2_clock_jerk: float = 0.0
    station2_clock_snap: float = 0.0


@dataclass
class CorReadOptions:
    length: int | None = None
    skip: int = 0
    loop_index: int = 0
    is_cumulate: bool = False
    pp_flag_ranges: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class PhaseCorrection:
    delay_samples: float = 0
    rate_hz: float = 0
    acceleration_hz_per_s: float = 0
    jerk_hz_per_s2: float = 0
    snap_hz_per_s3: float = 0
    start_time_offset_sec: float = 0

    def is_zero(self):
        return not any(
            (
                self.delay_samples,
                self.rate_hz,
                self.acceleration_hz_per_s,
                self.jerk_hz_per_s2,
                self.snap_hz_per_s3,
            )
        )


@dataclass
class LibraryOptions:
    correction: PhaseCorrection = field(default_factory=PhaseCorrection)
    search_mode: SearchMode | str | None = None
    rfi_channel_ranges: list[tuple[int, int]] = field(default_factory=list)
    delay_window: tuple[float, float] | None = None
    rate_window: tuple[float, float] | None = None
    delay_rate_mask: tuple[float, float, float, float] | None = None
    frequency_window_mhz: tuple[float, float] | None = None
    rate_padding: int = _native.DEFAULT_RATE_PADDING
    iter: int = 5
    cpu: int = 0
    bandpass: np.ndarray | None = None


class AnalysisResults:
    def fitted_delay_rate(self):
        """Return fitted samples and Hz, raising ValueError for a rejected fit."""
        if self.group_delay_error is not None:
            raise ValueError(self.group_delay_error)
        return self._fit


class _StationResults:
    """The last axis of az, el and hgt follows the baseline order in the file."""

    @property
    def stations(self) -> tuple[str, str]:
        return self.header.station1_name, self.header.station2_name

    @property
    def ant1_az(self):
        return self.az.T[0]

    @property
    def ant2_az(self):
        return self.az.T[1]

    @property
    def ant1_el(self):
        return self.el.T[0]

    @property
    def ant2_el(self):
        return self.el.T[1]

    @property
    def ant1_hgt(self):
        return self.hgt.T[0]

    @property
    def ant2_hgt(self):
        return self.hgt.T[1]


class _SingleWindow(_StationResults):
    @property
    def az(self) -> np.ndarray:
        """Source azimuth at both stations, in degrees."""
        return np.array([self.analysis.ant1_az, self.analysis.ant2_az])

    @property
    def el(self) -> np.ndarray:
        """Source elevation at both stations, in degrees."""
        return np.array([self.analysis.ant1_el, self.analysis.ant2_el])

    @property
    def hgt(self) -> np.ndarray:
        """WGS84 ellipsoidal height of both stations, in metres."""
        return np.array([self.analysis.ant1_hgt, self.analysis.ant2_hgt])

    @property
    def mjd(self) -> float:
        """Modified Julian date at the start of the window."""
        return self.analysis.mjd


class FringeSearchOutput(_SingleWindow):
    """Search metadata, analysis and complex delay/rate and frequency/rate planes."""

    @property
    def delay(self):
        """Residual delay in samples."""
        return self.analysis.fitted_delay_rate()[0]

    @property
    def rate(self):
        """Residual fringe rate in Hz."""
        return self.analysis.fitted_delay_rate()[1]

    @property
    def snr(self):
        return self.analysis.delay_snr

    @property
    def amp(self):
        """Amplitude in percent, like the CLI Amp column."""
        return self.analysis.delay_max_amp * 100

    @property
    def noise(self):
        """Noise level in percent."""
        return self.analysis.delay_noise * 100

    @property
    def phase(self):
        """Phase in degrees."""
        return self.analysis.delay_phase

    @property
    def plane(self):
        return self.delay_rate_plane

    def __repr__(self):
        if self.analysis.group_delay_error is not None:
            return f"Group delay fit failed: {self.analysis.group_delay_error}"
        return (
            f"{self.header.source_name}  delay={self.delay:.9g} samples  "
            f"rate={self.rate:.9g} Hz  SNR={self.snr:.1f}  "
            f"amp={self.amp:.6g}%  phase={self.phase:.3f}°"
        )


@dataclass(repr=False)
class FringeSeries(_StationResults):
    """One point per search window, without retaining the individual FFT planes.

    time is the start in seconds from the file epoch, obs_time the recorded UTC
    datetime. Delay is in samples, rate in Hz, amplitude/noise in %, phase in degrees.
    az and el (degrees) and hgt (WGS84 metres) have shape (windows, 2).
    Columns follow stations. mjd is the modified Julian date of each window start.
    A rejected group-delay fit leaves NaNs in delay/rate and a reason in group_delay_error.
    """

    header: CorHeader
    time: np.ndarray
    obs_time: np.ndarray
    mjd: np.ndarray
    az: np.ndarray
    el: np.ndarray
    hgt: np.ndarray
    first_sector: np.ndarray
    length_sectors: int
    delay: np.ndarray
    rate: np.ndarray
    amp: np.ndarray
    phase: np.ndarray
    snr: np.ndarray
    noise: np.ndarray
    group_delay_error: np.ndarray

    def __len__(self):
        return len(self.time)

    def __repr__(self):
        return (
            f"FringeSeries({self.header.source_name!r}, {len(self)} windows, "
            f"{self.length_sectors} sectors/window)"
        )


class FrequencySpectrum(_SingleWindow):
    """Complex cross spectrum with frequency_mhz, header, obs_time and analysis."""

    def __iter__(self):
        return iter((self.frequency_mhz, self.spectrum))

    def __repr__(self):
        return f"FrequencySpectrum({self.header.source_name!r}, {len(self.spectrum)} channels)"


def read_cor(path, options=None):
    """Read a file into a CorData with writable complex64 visibility rows."""
    return _native.read_cor(path, options or CorReadOptions())


read_cor_file = read_cor_with_options = read_cor_file_with_options = read_cor


def read_cor_bytes(payload, options=None):
    return _native.read_cor_bytes(payload, options or CorReadOptions())


def search_cor_bytes(payload, read_options=None, options=None):
    """Search using the recorded sector timestamps, including gaps."""
    return _native.search_cor_bytes(
        payload, read_options or CorReadOptions(), options or LibraryOptions()
    )


def fringe_search(data, options=None):
    """Run the standard pipeline without refinement unless search_mode is set."""
    return _native.analyze(data, options or LibraryOptions(), "fringe")


def delay_search(data, options=None):
    """Search with peak refinement by default."""
    return _native.analyze(data, options or LibraryOptions(), "delay")


def delay_search_at_times(data, options, times):
    """Search using one time in seconds per visibility row."""
    return _native.analyze(data, options or LibraryOptions(), "times", times)


def frequency_spectrum(data, options=None):
    return _native.analyze(data, options or LibraryOptions(), "spectrum")

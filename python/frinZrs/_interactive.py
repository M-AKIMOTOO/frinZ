"""Short forms for analyzing one scan at a time."""

import warnings
from contextvars import ContextVar
from numbers import Integral
from operator import index
from os import PathLike
from pathlib import Path

import numpy as np

from . import _native
from ._native import CorData, read_bandpass
from ._api import (
    CorReadOptions,
    LibraryOptions,
    PhaseCorrection,
    FringeSearchOutput,
    FringeSeries,
    FrequencySpectrum,
    read_cor,
    read_cor_bytes,
)


_current = ContextVar("frinZrs.current", default=None)
_table = ContextVar("frinZrs.table", default=None)


def clear():
    """Release the current scan and bandpass table in this context."""
    _current.set(None)
    _table.set(None)


def _select(source, length=None, skip=0, flags=None):
    if (length is not None and length < 0) or skip < 0:
        raise ValueError("length and skip must be nonnegative sector counts")
    if source is None:
        source = _current.get()
        if source is None:
            raise RuntimeError('No scan selected. Call read("data.cor") or pass a file.')
    if isinstance(source, CorData):
        if flags is not None:
            raise ValueError("Set flags when reading the file")
        return source._window(skip, length or 0) if skip or length else source
    opts = CorReadOptions(length=length, skip=skip, pp_flag_ranges=flags or [])
    if isinstance(source, bytes):
        return read_cor_bytes(source, opts)
    return read_cor(source, opts)


def _remember(data):
    _current.set(data)
    return data


def read(path=None, *, length=None, skip=0, flags=None) -> CorData:
    """Select a .cor path, bytes or CorData. read() returns the selected scan.

    skip and length count sectors. flags=[(start, end)] zeros inclusive sectors.
    """
    return _remember(_select(path, length, skip, flags))


def header(filepath=None) -> dict:
    """Read just the header or inspect the current scan (frinZrs 0.1 format)."""
    h = (
        _native.read_header(filepath)
        if isinstance(filepath, (str, PathLike))
        else _select(filepath).header
    )
    result = dict(
        magic_word=int.from_bytes(h.magic_word, "little"),
        header_version=h.header_version,
        software_version=h.software_version,
        sampling_speed=h.sampling_speed,
        observed_sky_freq=h.observing_frequency,
        fft_point=h.fft_point,
        num_sector=h.number_of_sector,
    )
    for station in ("station1", "station2"):
        result[station + "_name"] = getattr(h, station + "_name")
        for axis, value in zip("xyz", getattr(h, station + "_position")):
            result[station + "_pos_" + axis] = value
        result[station + "_key"] = getattr(h, station + "_code")
    result.update(
        source_name=h.source_name, source_ra=h.source_position_ra, source_dec=h.source_position_dec
    )
    return result


def visibility(filepath=None) -> np.ndarray:
    """Return a complex128 copy as in frinZrs 0.1. Use read().visibility for a view."""
    return _select(filepath).visibility.astype(np.complex128)


def timecorr(data=None, *, delay=0, rate=0, acel=0, jerk=0, snap=0) -> CorData:
    """Select a corrected copy. delay is in samples, rate in Hz, acel in Hz/s.

    Corrections use recorded times from the file start. Repeated calls accumulate.
    """
    corr = PhaseCorrection(delay, rate, acel, jerk, snap)
    return _remember(_native.timecorr(_select(data), corr))


def _resolve_table(table, data):
    if table is None:
        table = _table.get()
        if table is None:
            raise RuntimeError("Call bptable() or supply a bandpass table or .npz path")
    if isinstance(table, (str, PathLike)):
        table = read_bandpass(table)
    table = np.asarray(table, dtype=np.complex64)
    n = data.visibility.shape[1]
    if table.shape != (n,):
        raise ValueError(f"Expected {n} bandpass channels, got shape {table.shape}")
    return table


def bandpass(table=None, *, data=None) -> CorData:
    """Select a calibrated copy using an array, NPZ/BIN path or the last bptable()."""
    scan = _select(data)
    return _remember(_native.bandpass(scan, _resolve_table(table, scan)))


def _rfi(data, ranges):
    if ranges is None:
        return []
    if isinstance(ranges, str):
        ranges = [ranges]
    elif len(ranges) == 2 and all(isinstance(x, (int, np.integer)) for x in ranges):
        ranges = [ranges]
    pairs = [r if isinstance(r, str) else f"{r[0]},{r[1]}" for r in ranges]
    if any("," not in pair for pair in pairs):
        raise ValueError("Use MHz pairs such as rfi=(10, 20), or run() for histogram/NPZ masks")
    h = data.header
    return _native.rfi_ranges(pairs, h.sampling_speed, h.fft_point)


def _options(data, mode, iterations, cpu, delay, rate, rfi, table):
    if mode is True:
        mode = "peak"
    elif mode is False:
        mode = None
    if iterations is None:
        iterations = _native.default_iterations(mode)
    return LibraryOptions(
        search_mode=mode,
        iter=iterations,
        cpu=cpu,
        correction=PhaseCorrection(delay, rate),
        rfi_channel_ranges=_rfi(data, rfi),
        bandpass=None if table is None else _resolve_table(table, data),
    )


def _loop_input(data, length, loop, skip, times):
    """Bound file reads to the requested span. Keep an existing scan intact."""
    skip = index(skip)
    length = 0 if length is None else index(length)
    if skip < 0 or length < 0:
        raise ValueError("length and skip must be nonnegative sector counts")
    limit = None if loop == "all" else index(loop)
    if limit is not None and (isinstance(loop, bool) or limit < 1):
        raise ValueError('loop must be a positive integer or "all"')
    # Explicit times refer to all input sectors, before skip and length.
    if data is None or isinstance(data, CorData) or times is not None:
        source = _select(data)
        start = skip
    else:
        span = min(length * limit, 2**31 - 1) if length and limit else None
        source = _select(data, span, skip)
        start = 0
    available = source.sectors_read - start
    if available <= 0:
        raise ValueError("skip exceeds available sectors")
    # Same as process_cor_file: only use a partial window if no complete one fits.
    width = min(length or available, available)
    count = available // width
    if limit is not None:
        if count < limit:
            warnings.warn(
                f"Only {count} of {limit} requested windows fit in the {available} "
                "available sectors after skip.",
                stacklevel=3,
            )
        count = min(count, limit)
    return source, start, width, count


def _search_series(source, start, width, count, opts, times):
    epochs = source.times if times is None else np.asarray(times, dtype=float)
    if epochs.shape != (source.sectors_read,) or not np.isfinite(epochs).all():
        raise ValueError("Expected one finite time per input sector")
    starts = start + np.arange(count) * width
    series = FringeSeries(
        header=source.header,
        time=epochs[starts],
        obs_time=np.empty(count, dtype=object),
        mjd=np.empty(count),
        az=np.empty((count, 2)),
        el=np.empty((count, 2)),
        hgt=np.empty((count, 2)),
        first_sector=source.first_sector + starts,
        length_sectors=width,
        delay=np.full(count, np.nan),
        rate=np.full(count, np.nan),
        amp=np.empty(count),
        phase=np.empty(count),
        snr=np.empty(count),
        noise=np.empty(count),
        group_delay_error=np.empty(count, dtype=object),
    )
    for i, first in enumerate(starts):
        end = first + width
        custom = None if times is None else epochs[first:end]
        result = _native.scan(source, opts, "search", times=custom, window=(first, end))
        series.obs_time[i] = result.obs_time
        series.mjd[i] = result.mjd
        series.az[i] = result.az
        series.el[i] = result.el
        series.hgt[i] = result.hgt
        series.amp[i] = result.amp
        series.phase[i] = result.phase
        series.snr[i] = result.snr
        series.noise[i] = result.noise
        series.group_delay_error[i] = result.analysis.group_delay_error
        if series.group_delay_error[i] is None:
            series.delay[i], series.rate[i] = result.analysis.fitted_delay_rate()
        del result
    return series


def search(
    data=None,
    *args,
    mode="peak",
    length=None,
    loop=None,
    skip=0,
    delay=0,
    rate=0,
    drange=None,
    rrange=None,
    mask=None,
    rfi=None,
    bandpass=None,
    iter=None,
    cpu=0,
    times=None,
) -> FringeSearchOutput | FringeSeries:
    """Search a file or current scan. Without loop, return a single fit and .plane.

    search(length=16, loop=10, skip=8) searches ten consecutive 16-sector
    windows after skipping eight sectors. search(16, 10, 8) is equivalent.
    Use loop="all" for every full window. An explicit loop returns a FringeSeries
    with arrays .time, .obs_time, .amp, .phase, .snr, .noise, .delay and .rate.

    .az and .el (degrees) and .hgt (WGS84 metres) follow .stations order.
    Their shape is (2,) for a single fit or (windows, 2) for a series.
    .mjd gives the modified Julian date at each window start.

    mode: peak, deep, coherent, fringe, group-delay or None (no refinement).
    drange and rrange are (min, max). rfi takes MHz pairs. delay, rate and
    bandpass are applied for this call only. For loops, times must include all
    input sectors before skipping. obs_time always reports the recorded UTC time.
    """
    # Keep search(path, "deep") and allow search(length, loop, skip) on a loaded scan.
    if isinstance(data, Integral):
        if (
            len(args) > 2
            or length is not None
            or (args and loop is not None)
            or (len(args) == 2 and skip)
        ):
            raise TypeError("Expected search(length, loop, skip) without duplicate arguments")
        length, data = data, None
        if args:
            loop = args[0]
        if len(args) == 2:
            skip = args[1]
    elif args:
        if len(args) != 1 or mode != "peak":
            raise TypeError("Expected search(data, mode) with window options by keyword")
        mode = args[0]

    if loop is None:
        scan = _select(data, length, skip)
    else:
        scan, start, width, count = _loop_input(data, length, loop, skip, times)
    opts = _options(scan, mode, iter, cpu, delay, rate, rfi, bandpass)
    opts.delay_window, opts.rate_window, opts.delay_rate_mask = drange, rrange, mask
    if loop is None:
        result = _native.scan(scan, opts, "search", times=times)
    else:
        result = _search_series(scan, start, width, count, opts, times)
    _remember(scan)
    return result


def _spectrum(product, data, length, skip, search, delay, rate, rfi, table, iterations, cpu, save):
    scan = _select(data, length, skip)
    opts = _options(scan, search, iterations, cpu, delay, rate, rfi, table)
    if save is not None and Path(save).suffix.lower() != ".npz":
        raise ValueError("save must be an .npz path")
    result = _native.scan(scan, opts, product, save)
    if product == "spectrum":
        _remember(scan)
    return result


def spectrum(
    data=None,
    *,
    length=None,
    skip=0,
    search=None,
    delay=0,
    rate=0,
    rfi=None,
    bandpass=None,
    iter=None,
    cpu=0,
    save=None,
) -> FrequencySpectrum:
    """Return frequency_mhz, complex_spectrum. Set search=True to refine first."""
    return _spectrum(
        "spectrum", data, length, skip, search, delay, rate, rfi, bandpass, iter, cpu, save
    )


def bptable(
    data=None,
    *,
    length=None,
    skip=0,
    search=None,
    delay=0,
    rate=0,
    rfi=None,
    iter=None,
    cpu=0,
    save=None,
) -> np.ndarray:
    """Make and remember a complex bandpass table without switching the target scan.

    bptable("cal.cor", search=True, save="bp.npz") also saves a CLI-readable table.
    """
    result = _spectrum(
        "bptable", data, length, skip, search, delay, rate, rfi, None, iter, cpu, save
    )
    _table.set(result.spectrum)
    return result.spectrum

# frinZrs

Search VLBI fringes, calibrate bandpasses and inspect complex spectra in Python
using the Rust frinZ engine for the Yamaguchi Interferometer and Japanese VLBI Network.

## Quick start

```sh
python -m pip install -U frinZrs
```

```python
import frinZrs as frinZ

raw = frinZ.read("data.cor", length=64)
result = frinZ.search()
print(result.delay, result.rate, result.snr)

frinZ.timecorr(delay=0.01, rate=0.001)
freq_mhz, spectrum = frinZ.spectrum()
```

Delay is in samples, rate in Hz, amplitude in percent and phase in degrees.
`read()` returns the current scan. Corrections select a new copy, so
`frinZ.read(raw)` restores the original samples.

## Track short-term variability

```python
raw = frinZ.read("data.cor")
r = frinZ.search(length=16, loop=10, skip=8)
print(r.time, r.amp, r.phase, r.snr, r.delay, r.rate)
print(r.mjd, r.stations, r.az, r.el, r.hgt)
print(r.ant1_el, r.ant2_el)

fine = frinZ.search(length=1, loop="all")
```

Skip and length count sectors. Each window starts immediately after the previous
one. The result holds one NumPy array per measurement, without retaining FFT
planes. `r.time` is seconds from the file start, including gaps, and `r.obs_time`
contains UTC start times. Omit `loop` to get a single fit with its FFT plane.

For each window, `r.az` and `r.el` give the source azimuth and elevation in
degrees. `r.hgt` gives the WGS84 ellipsoidal height of each antenna in metres.
These three arrays have shape `(windows, 2)` in `r.stations` order.
`r.mjd` gives the modified Julian date at each window start.

## Bandpass calibration

```python
bp = frinZ.bptable("cal.cor", search=True, save="bp.npz")
result = frinZ.search("target.cor", bandpass=bp)
print(result)
```

## Reproduce a Rust CLI run

```python
frinZ.run("frinZ --input data.cor --length 64 --search peak --plot")
```

The bundled command reads the file again and uses the options on the command line.
Run `python -m frinZrs --help` for more options.

## Compatibility

Version 5.7.2 adds windowed searches and station coordinates. It retains the earlier
`header(path)` and `visibility(path)` functions. Use CPython 3.10–3.13 and NumPy.
Wheels are provided for Windows x64 and Linux x86-64 (glibc 2.39 or newer).
When no matching wheel is available, building from source requires a recent Rust
toolchain and native build dependencies. On Ubuntu install a C compiler,
pkg-config, libfontconfig1-dev and libfreetype-dev.

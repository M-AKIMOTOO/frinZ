import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import frinZrs as frinz


def synthetic_cor():
    times = np.array([0, 1, 2, 3, 5, 7, 8, 9, 10])
    header = bytearray(256)
    struct.pack_into(
        "<4siiidii", header, 0, bytes.fromhex("83 f9 a2 3e"), 1, 1, 64000000, 8.4e9, 64, len(times)
    )
    struct.pack_into("<3d", header, 48, 6378137, 0, 0)
    struct.pack_into("<3d", header, 96, 6378137, 100, 0)
    header[128:132] = b"TEST"
    f = np.arange(32) / 64
    cycles = -13.246813579 * f + 0.07123456789 * times[:, None] * (1 + f * 64e6 / 8.4e9)
    samples = np.exp(1j * (1.2 + 2 * np.pi * cycles)).astype("<c8")
    payload = bytearray(header)
    for t, row in zip(times, samples):
        sector = bytearray(128)
        struct.pack_into("<i", sector, 0, 1700000000 + t)
        struct.pack_into("<f", sector, 112, 1)
        payload.extend(sector)
        payload.extend(row.tobytes())
    return bytes(payload), times, samples


class TestBindings(unittest.TestCase):
    def setUp(self):
        self.payload, self.times, self.samples = synthetic_cor()
        self.data = frinz.read_cor_bytes(self.payload)

    def test_file_and_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.cor"
            path.write_bytes(self.payload)
            data = frinz.read_cor(
                path, frinz.CorReadOptions(skip=1, length=3, pp_flag_ranges=[(2, 2)])
            )
            self.assertEqual(data.header.source_name, "TEST")
            self.assertEqual(data.first_sector, 1)
            self.assertEqual(data.visibility.dtype, np.complex64)
            np.testing.assert_array_equal(data.visibility[[0, 2]], self.samples[[1, 3]])
            np.testing.assert_array_equal(data.visibility[1], 0)
            bp = path.with_suffix(".bin")
            self.samples[0].tofile(bp)
            np.testing.assert_array_equal(frinz.read_bandpass(bp), self.samples[0])

    def test_recorded_epochs(self):
        opts = frinz.LibraryOptions(
            search_mode=frinz.SearchMode.GroupDelay,
            cpu=1,
            iter=1,
            delay_window=(-14, -12),
            rate_window=(0.06, 0.09),
            rfi_channel_ranges=[(13, 19)],
            bandpass=np.ones(32, dtype=np.complex64),
        )
        result = frinz.search_cor_bytes(self.payload, options=opts)
        direct = frinz.delay_search_at_times(self.data, opts, self.times.astype(float))
        np.testing.assert_array_equal(result.delay_rate_plane, direct.delay_rate_plane)
        self.assertEqual(result.analysis.group_delay.visibilities, 9 * 24)
        delay, rate = result.analysis.fitted_delay_rate()
        self.assertAlmostEqual(delay, -13.246813579, places=6)
        self.assertAlmostEqual(rate, 0.07123456789, places=8)

    def test_correction_and_spectrum(self):
        correction = frinz.PhaseCorrection(delay_samples=1.25, rate_hz=-0.01)
        expected = frinz.frequency_spectrum(self.data, frinz.LibraryOptions(correction=correction))
        np.testing.assert_array_equal(self.data.visibility, self.samples)
        frinz.apply_delay_rate_correction(self.data, correction)
        self.assertFalse(np.array_equal(self.data.visibility, self.samples))
        actual = frinz.frequency_spectrum(self.data)
        np.testing.assert_array_equal(actual.spectrum, expected.spectrum)
        np.testing.assert_array_equal(actual.frequency_mhz, np.arange(32))
        self.assertEqual(actual.spectrum.dtype, np.complex64)

    def test_numpy_input_and_search(self):
        data = frinz.CorData(self.data.header, self.samples, self.data.obs_time, 1.0)
        np.testing.assert_array_equal(data.visibility, self.samples)
        data.visibility[0] = 0
        self.data.visibility[0] = 0
        for mode in ("peak", "deep", "coherent"):
            opts = frinz.LibraryOptions(search_mode=mode, cpu=1, iter=1)
            actual = frinz.fringe_search(data, opts)
            expected = frinz.delay_search(self.data, opts)
            np.testing.assert_array_equal(actual.delay_rate_plane, expected.delay_rate_plane)
            self.assertEqual(actual.delay_rate_plane.dtype, np.complex64)

    def test_errors(self):
        with self.assertRaises(OSError):
            frinz.read_cor_bytes(b"")
        with self.assertRaises(ValueError):
            frinz.delay_search_at_times(self.data, None, [0])
        with self.assertRaises(ValueError):
            frinz.delay_search(self.data, frinz.LibraryOptions(search_mode="typo"))


class TestInteractive(unittest.TestCase):
    def setUp(self):
        frinz.clear()
        self.addCleanup(frinz.clear)
        self.payload, self.times, self.samples = synthetic_cor()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "A_B_2023318221320_TEST.cor"
        self.path.write_bytes(self.payload)

    def test_read_and_correct(self):
        with self.assertRaisesRegex(RuntimeError, "read"):
            frinz.search()
        original = frinz.read(self.path)
        self.assertIs(frinz.read(), original)
        self.assertEqual(frinz.header()["observed_sky_freq"], 8.4e9)
        self.assertEqual(frinz.header(self.path)["num_sector"], 9)
        self.assertEqual(frinz.visibility(self.path).dtype, np.complex128)
        np.testing.assert_array_equal(original.times, self.times)
        expected = frinz.search(delay=0.01, rate=0.001)
        corrected = frinz.timecorr(delay=0.01, rate=0.001)
        self.assertIs(frinz.read(), corrected)
        np.testing.assert_array_equal(original.visibility, self.samples)
        np.testing.assert_array_equal(frinz.search().plane, expected.plane)
        self.assertEqual(expected.plane.shape, (9, 64))
        self.assertIn("SNR=", repr(expected))

    def test_gaps_and_windows(self):
        r = frinz.search(self.payload, mode="group-delay")
        self.assertAlmostEqual(r.delay, -13.246813579, places=6)
        self.assertAlmostEqual(r.rate, 0.07123456789, places=8)
        data = frinz.read()
        opts = dict(skip=2, length=6, rate=0.1, rfi=(13, 19))
        a = frinz.search(data, **opts)
        b = frinz.search(self.path, **opts)
        self.assertEqual(a.obs_time, b.obs_time)
        np.testing.assert_array_equal(a.plane, b.plane)
        with self.assertRaises(ValueError):
            frinz.search(mode="typo")
        with self.assertRaises(ValueError):
            frinz.read(skip=99)
        self.assertEqual(frinz.read().first_sector, 2)

    def test_bandpass(self):
        path = self.folder / "bp.npz"
        raw = frinz.read(self.path)
        with self.assertRaises(RuntimeError):
            frinz.bandpass()
        table = frinz.bptable(self.path, search=True, save=path)
        self.assertIs(frinz.read(), raw)
        np.testing.assert_array_equal(frinz.read_bandpass(path), table)
        freq, spec = frinz.spectrum(search=True)
        np.testing.assert_array_equal(freq, np.arange(32))
        np.testing.assert_array_equal(spec, table)
        calibrated = frinz.bandpass()
        self.assertIs(calibrated, frinz.read())
        np.testing.assert_array_equal(
            frinz.bandpass(path, data=raw).visibility, calibrated.visibility
        )
        gains = np.ones(32, dtype=complex)
        np.divide(table.astype(complex).mean(), table, out=gains, where=abs(table) > 1e-9)
        np.testing.assert_allclose(calibrated.visibility, self.samples * gains, rtol=1e-6)
        np.testing.assert_array_equal(raw.visibility, self.samples)
        with self.assertRaises(ValueError):
            frinz.bandpass(table[:-1])

    def test_track_short_amplitude_changes(self):
        raw = frinz.read(self.path)
        gains = np.array([1, 2, 4, 2, 1, 1, 0.5, 1, 1])
        raw.visibility[:] *= gains[:, None]
        result = frinz.search(length=1, loop="all")
        self.assertIsInstance(result, frinz.FringeSeries)
        self.assertEqual(len(result), 9)
        np.testing.assert_array_equal(result.time, self.times)
        np.testing.assert_allclose(result.amp / result.amp[0], gains, rtol=1e-5)
        np.testing.assert_array_equal(
            [(t - raw.obs_time).total_seconds() for t in result.obs_time], self.times
        )
        self.assertIs(frinz.read(), raw)
        np.testing.assert_array_equal(frinz.search(1, 3, 2).amp, result.amp[2:5])
        self.assertIsInstance(frinz.search(raw, "deep"), frinz.FringeSearchOutput)

    def test_window_boundaries(self):
        data = frinz.read(self.path, skip=1, length=7)
        result = frinz.search(length=2, loop="all")
        np.testing.assert_array_equal(result.first_sector, [1, 3, 5])
        np.testing.assert_array_equal(result.time, self.times[[1, 3, 5]])
        with self.assertWarns(UserWarning):
            limited = frinz.search(length=2, loop=10)
        np.testing.assert_array_equal(limited.delay, result.delay)
        partial = frinz.search(length=8, skip=4, loop=1)
        self.assertEqual((len(partial), partial.length_sectors), (1, 3))
        self.assertIs(frinz.read(), data)
        for kw in (
            dict(loop=0),
            dict(loop=-2),
            dict(loop=2, skip=7),
            dict(loop=2, length=-1),
            dict(loop=2, length=2, times=[0]),
        ):
            with self.assertRaises(ValueError):
                frinz.search(**kw)
        self.assertIs(frinz.read(), data)

    def test_loop_with_corrections_and_custom_times(self):
        frinz.read(self.path)
        data = frinz.timecorr(delay=0.01, rate=0.001)
        custom = self.times * 1.1
        opts = dict(
            bandpass=np.linspace(0.7, 1, 32, dtype=np.complex64),
            rfi=(13, 19),
            rate=-0.02,
            mode="deep",
            cpu=1,
        )
        result = frinz.search(data, length=3, loop=2, skip=1, times=custom, **opts)
        np.testing.assert_array_equal(result.time, custom[[1, 4]])
        direct = frinz.search(self.path, length=3, loop=2, skip=1, times=custom)
        np.testing.assert_array_equal(direct.time, result.time)
        for i, start in enumerate((1, 4)):
            expected = frinz.search(
                data, length=3, skip=start, times=custom[start : start + 3], **opts
            )
            for key in ["amp", "phase", "delay", "rate", "snr", "obs_time"]:
                self.assertEqual(getattr(result, key)[i], getattr(expected, key))

    def test_station_columns_follow_recorded_window_times(self):
        payload = bytearray(self.payload)
        payload[32:40] = b"YAMAGU32"
        payload[80:88] = b"HITACH32"
        struct.pack_into("<3d", payload, 48, -3502544.587, 3950966.235, 3566381.192)
        struct.pack_into("<3d", payload, 96, -3961788.974, 3243597.492, 3790597.692)
        data = frinz.read(bytes(payload))
        series = frinz.search(data, length=2, skip=1, loop="all")
        self.assertEqual(series.stations, ("YAMAGU32", "HITACH32"))
        self.assertEqual(len(series), 4)
        np.testing.assert_allclose(
            (series.mjd - series.mjd[0]) * 86400, series.time - series.time[0], atol=1e-6
        )
        for key in ("az", "el", "hgt"):
            values = getattr(series, key)
            self.assertEqual(values.shape, (4, 2))
            self.assertNotEqual(values[0, 0], values[0, 1])
            np.testing.assert_array_equal(values[:, 0], getattr(series, "ant1_" + key))
            np.testing.assert_array_equal(values[:, 1], getattr(series, "ant2_" + key))
        self.assertTrue(np.all(np.ptp(series.az, axis=0) > 0))
        self.assertTrue(np.all(np.ptp(series.el, axis=0) > 0))
        self.assertTrue(np.all(np.ptp(series.hgt, axis=0) == 0))
        for i, start in enumerate(series.first_sector):
            single = frinz.search(data, length=2, skip=start)
            self.assertEqual(single.stations, series.stations)
            self.assertEqual(single.mjd, series.mjd[i])
            self.assertEqual(single.noise, series.noise[i])
            for key in ("az", "el", "hgt"):
                pair = [getattr(single.analysis, f"ant{n}_{key}") for n in (1, 2)]
                np.testing.assert_array_equal(getattr(single, key), pair)
                np.testing.assert_array_equal(getattr(series, key)[i], pair)
        spec = frinz.spectrum()
        self.assertEqual(spec.stations, single.stations)
        for key in ("az", "el", "hgt", "mjd"):
            np.testing.assert_array_equal(getattr(spec, key), getattr(single, key))

    def test_loop_rejected_fit_preserves_time_axis(self):
        data = frinz.read(self.path)
        data.visibility[3:6] = 0
        result = frinz.search(length=3, loop=3, mode="group-delay")
        np.testing.assert_array_equal(result.time, self.times[::3])
        self.assertIsNotNone(result.group_delay_error[1])
        for key in ("az", "el", "hgt", "mjd"):
            self.assertTrue(np.all(np.isfinite(getattr(result, key)[1])))
        np.testing.assert_array_equal(np.isnan(result.delay), [False, True, False])
        np.testing.assert_array_equal(np.isnan(result.rate), [False, True, False])

    def test_loop_matches_cli(self):
        import os

        payload = bytearray(self.payload)
        for i in range(9):
            # The integration time of the last sector in each window can change.
            struct.pack_into("<f", payload, 256 + i * (128 + 64 * 4) + 112, 0.5 if i == 4 else 1)
        self.path.write_bytes(payload)
        kw = dict(length=2, skip=1, loop=4, delay=0.01, rate=0.001, cpu=1)
        run = frinz.run(
            self.path,
            search="peak",
            cwd=self.folder,
            env=dict(os.environ, HOME=str(self.folder)),
            capture_output=True,
            **kw,
        )
        rows = [line.split() for line in run.stdout.splitlines() if line.lstrip()[:1].isdigit()]
        self.assertEqual(len(rows), 4)
        result = frinz.search(self.path, **kw)
        for field, col, tol in (
            ("delay", 9, 1e-6),
            ("rate", 10, 1e-7),
            ("amp", 5, 0.01),
            ("phase", 7, 0.00051),
            ("snr", 6, 0.051),
        ):
            np.testing.assert_allclose(
                getattr(result, field), [float(r[col]) for r in rows], atol=tol
            )
        for key, col in (("az", 11), ("el", 12), ("hgt", 13)):
            expected = [[float(row[col]), float(row[col + 3])] for row in rows]
            np.testing.assert_allclose(getattr(result, key), expected, rtol=0, atol=0.00051)
        np.testing.assert_allclose(
            result.mjd, [float(row[17]) for row in rows], rtol=0, atol=0.0000051
        )
        self.assertEqual([t.strftime("%H:%M:%S") for t in result.obs_time], [r[1] for r in rows])

    def test_cli_reproduction(self):
        import os

        env = dict(os.environ, HOME=str(self.folder))
        opts = dict(cwd=self.folder, env=env, capture_output=True)
        command = f'frinZ --input "{self.path}" --search peak --skip 1 --length 7 --rate 0.001'
        run = frinz.run(command, **opts)
        kw = dict(skip=1, length=7, rate=0.001)
        by_name = frinz.run(self.path, search="peak", **kw, **opts)
        self.assertEqual(run.stdout, by_name.stdout)
        fields = run.stdout.splitlines()[-1].split()
        result = frinz.search(self.path, **kw)
        np.testing.assert_allclose(
            [result.amp, result.delay, result.rate],
            [float(fields[i]) for i in (5, 9, 10)],
            rtol=1e-7,
        )
        self.assertAlmostEqual(result.snr, float(fields[6]), places=1)
        self.assertAlmostEqual(result.phase, float(fields[7]), places=3)
        bad = frinz.run(["--invalid-option"], **opts, check=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(frinz.read().sectors_read, 7)

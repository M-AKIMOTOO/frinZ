"""End-to-end native .cor injection. Run with a frinZ binary and optional trial count."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import shutil
import tempfile

import numpy as np

N, CH, CADENCE = 480, 16, 30
T0 = 1769000000
F0, FS = 8.2e9, 256000000
A = np.array([-3500000., 4000000., 3600000.])
B = np.array([-4100000., 2450000., 4200000.])
RA, DEC = 1.23, 0.76
TRUE = np.array([1.7, -1.2, 0.4])
MAS = np.deg2rad(1/3600000)
TIMES = T0 + np.arange(N)*CADENCE


def encode(path, z, reference=False, times=TIMES):
    """Header and sector layout generated independently from the Rust reader."""
    header = bytearray(256)
    struct.pack_into("<4siiidii", header, 0, bytes.fromhex("83f9a23e"), 1, 1, FS, F0, 2*CH, N)
    for p, station, xyz in [(32, b"west", A), (80, b"east", B)]:
        struct.pack_into("<8s8xddd", header, p, station, *xyz)
    struct.pack_into("<16sdd", header, 128, b"ref" if reference else b"target",
                     RA + (1e-5 if reference else 0), DEC)
    with path.open("wb") as stream:
        stream.write(header)
        for time, row in zip(times, z, strict=True):
            stream.write(struct.pack("<i4xii96xf12x", time, time + CADENCE, 0, CADENCE))
            stream.write(row.astype("<c8").tobytes())


def signal(l, m):
    # Rotate *sky vectors* to ECEF, then dot their difference with the baseline.
    # Do not use frinZ's uvw, sidereal-angle or phase routines.
    d = (TIMES + CADENCE/2 - 946728000)/86400
    centuries = d/36525
    gst = np.deg2rad((280.46061837 + 360.98564736629*d + .000387933*centuries**2
                      - centuries**3/38710000) % 360)
    a = RA - gst
    c, s = np.cos(a), np.sin(a)
    direction = np.stack([c*np.cos(DEC), s*np.cos(DEC), np.full(N, np.sin(DEC))])
    east = np.stack([-s, c, np.zeros(N)])
    north = np.cross(direction.T, east.T).T
    delta = east*l + north*m - direction*((l*l + m*m)/(1+np.sqrt(1-l*l-m*m)))
    delay = (B-A) @ delta / 299792458
    return np.exp(2j*np.pi*np.outer(delay, F0+np.arange(CH)*FS/(2*CH)))


def run(binary, trials):
    rng = np.random.default_rng(317120)
    model = signal(*(TRUE[:2]*MAS))
    cases = [
        ("phase", "--imaging", "sky.cor"),
        ("rate", "--fringe-rate-mapping lag:10", "rate.cor"),
        ("reference", "--in-beam --reference-cor ref.cor", "target.cor")
    ]
    stats = {k: [] for k, _, _ in cases}
    results = {k: {"args": options} for k, options, _ in cases}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def invoke(name, args, ok=True):
            command = [binary, "--input", name, *args.split()]
            res = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=90,
                                 env=dict(os.environ, HOME=directory, RAYON_NUM_THREADS="4"))
            assert (res.returncode == 0) == ok, (command, res.stdout, res.stderr)
            return res.stdout if ok else res.stderr

        def measure(name, args):
            out = invoke(name, args+" --measure-point 1.6 -1.1")
            path = root/out.split("Measurement saved to ")[-1].splitlines()[0]
            report = json.loads(path.read_text())
            samples = np.array([b["estimate_excluding_block"] for b in report["blocks"]])
            cov = np.cov(samples.T)*(len(samples)-1)**2/len(samples)
            np.testing.assert_allclose(cov, report["jackknife_covariance"], rtol=1e-6, atol=1e-19)
            np.testing.assert_allclose(np.sqrt(cov.diagonal()), report["standard_error"])
            if report["reference_cor"]:
                # Rotate the target Cartesian vector into the reference tangent frame.
                a = np.array([np.cos(DEC), 0, np.sin(DEC)])
                east = np.array([0, 1, 0])
                north = np.cross(a, east)
                x, y = np.array(report["estimate"][:2])*MAS
                sky = a*np.sqrt(1-x*x-y*y) + east*x + north*y
                r = np.array([np.cos(1e-5)*np.cos(DEC), np.sin(1e-5)*np.cos(DEC), np.sin(DEC)])
                re = np.array([-np.sin(1e-5), np.cos(1e-5), 0.])
                np.testing.assert_allclose(report["relative_to_reference"]["estimate"][:2],
                                           [sky@re/MAS, sky@np.cross(r, re)/MAS], atol=1e-7)
            return report, hashlib.sha256(path.read_bytes()).hexdigest()

        for i in range(trials):
            common = np.exp(1j*rng.uniform(-np.pi, np.pi, (N, CH)))
            fixed = np.exp(1j*rng.uniform(-np.pi, np.pi, (1, CH)))

            def noise():
                return rng.normal(size=model.shape) + 1j*rng.normal(size=model.shape)

            encode(root/"sky.cor", TRUE[2]*model + .01*noise())
            encode(root/"rate.cor", TRUE[2]*model*fixed + .01*noise())
            encode(root/"target.cor", 2*TRUE[2]*model*common + .02*noise())
            encode(root/"ref.cor", 2*common + .002*noise(), True)
            for key, options, name in cases:
                result, digest = measure(name, options)
                estimates = np.array(result["estimate"])
                errors = np.array(result["standard_error"])
                stats[key].append((estimates, errors))
                if i == 0:
                    assert digest == measure(name, options)[1]
                    print(key, estimates, errors, digest, flush=True)
                    results[key].update(first_output_sha256=digest, first_estimate=estimates.tolist(),
                                        first_standard_error=errors.tolist())
                    assert np.all(np.abs(estimates-TRUE) < 5*errors)
            if i == 0:
                report, _ = measure("sky.cor", "--imaging --point-channel 4 --flagging pp 3 5")
                assert report["channels"] == [4] and report["unflagged_sectors"] == N-3
                assert "Reference epoch" in bad_reference(root, common, invoke)
                invoke("target.cor", "--in-beam --reference-cor target.cor --measure-point 0 0", False)
                invoke("sky.cor", "--imaging --measure-point 0 0 --search peak", False)
                invoke("sky.cor", "--frmap lag:0 --measure-point 0 0", False)
                invoke("sky.cor", "--imaging --contamination-subtract absent.npz", False)
                invoke("sky.cor", "--frmap --contamination-subtract absent.npz", False)
                encode(root/"zero.cor", np.zeros_like(model))
                invoke("zero.cor", "--imaging --measure-point 0 0", False)
                invoke("zero.cor", "--frmap grid:64 snr:10 --npz")
                with np.load(next(root.rglob("zero*frmap.npz"))) as m:
                    assert not m["peak_accepted"][0] and "peak_ra_amplitude" not in m
                    assert not np.any(m["frmap"])
                assert not list(root.rglob("zero*peak.png"))
                # A known off-axis point exactly on a 0.1 mas pixel.
                encode(root/"point.cor", model)
                invoke("point.cor", "--imaging direct size:40 cell:0.0001 --npz")
                with np.load(next(root.rglob("point*imaging.npz"))) as m:
                    np.testing.assert_allclose(m["dirty_image"][32, 37], 1, atol=1e-6)
                    np.testing.assert_allclose(m["dirty_beam"][20, 20], 1, atol=1e-6)
                    assert np.unravel_index(m["dirty_image"].argmax(), (40,40)) == (32,37)
                # Cross-products preserve the target/reference amplitude ratio for a lag as well.
                result, _ = measure("target.cor", "--frmap lag:10 --reference-cor ref.cor")
                np.testing.assert_allclose(result["estimate"][2], TRUE[2], atol=.002)
                invoke("sky.cor", "--imaging --measure-point 0 0 --point-channel 0", False)
                invoke("sky.cor", "--inbeam --measure-point 0 0", False)
                invoke("sky.cor", "--imaging --inbeam", False)
                invoke("sky.cor", "--frmap --contamination", False)
        for key in stats:
            values, errors = np.asarray(stats[key]).transpose(1, 0, 2)
            z = (values-TRUE)/errors
            results[key].update(mean_bias=(values-TRUE).mean(axis=0).tolist(),
                                empirical_rms=np.sqrt(((values-TRUE)**2).mean(axis=0)).tolist(),
                                mean_standard_error=errors.mean(axis=0).tolist(),
                                mean_z=z.mean(axis=0).tolist(),
                                rms_z=np.sqrt((z*z).mean(axis=0)).tolist(),
                                within_one_se=(np.abs(z)<1).mean(axis=0).tolist())
            print(key, "mean normalized residual", z.mean(axis=0), "rms", np.sqrt((z*z).mean(axis=0)),
                  "within 1 SE", (np.abs(z)<1).mean(axis=0))
            if trials >= 64:
                assert np.max(abs(z.mean(axis=0))) < .5
                assert np.all((z.std(axis=0) > .6) & (z.std(axis=0) < 1.8))
    return dict(numpy=np.__version__, trials_per_mode=trials, seed=317120,
                parameters=["l_mas", "m_mas", "amplitude"], truth=TRUE.tolist(),
                executable_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), results=results)


def check_observations(binary, data):
    # Acceptance here tests routing and quality checks, not astrophysical truth.
    observations = {}
    for source in sorted(data.glob("*.cor")):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)/source.name
            shutil.copyfile(source, local)
            with local.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            case = {"sha256": digest}
            for mode in ("--imaging", "--frmap lag:2"):
                command = [binary, "--input", source.name, *mode.split(), "--measure-point", "0", "0",
                           "--point-channel", "10", "--point-blocks", "8"]
                res = subprocess.run(command, cwd=tmp, text=True, capture_output=True, timeout=120,
                                     env=dict(os.environ, HOME=tmp, RAYON_NUM_THREADS="4"))
                assert res.returncode in (0, 1) and "panicked" not in res.stderr
                if res.returncode:
                    assert "Error:" in res.stderr
                    case[mode] = {"rejected": res.stderr.strip().splitlines()[-1]}
                else:
                    output = Path(tmp)/res.stdout.split("Measurement saved to ")[-1].splitlines()[0]
                    case[mode] = {"output_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            with local.open("rb") as stream:
                assert digest == hashlib.file_digest(stream, "sha256").hexdigest()
            observations[source.name] = case
    if not observations:
        raise ValueError(f"No .cor files under {data}")
    return observations


def bad_reference(root, common, invoke):
    times = TIMES.copy()
    times[N//2] += 1
    encode(root/"bad.cor", 2*common, True, times)
    return invoke("target.cor", "--inbeam --reference-cor bad.cor --measure-point 1.6 -1.1", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("trials", type=int, nargs="?", default=1)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or not __debug__:
        parser.error("Use a positive trial count with Python assertions enabled")
    binary = args.binary.resolve()
    summary = run(binary, args.trials)
    if args.observations:
        summary["observations"] = check_observations(binary, args.observations)
    if args.report:
        args.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

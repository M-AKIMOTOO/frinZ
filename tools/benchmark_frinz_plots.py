"""Compare two frinZ executables on the reference cor files (requires Pillow).

Run from the repository root. Time the CLI including analysis and file output,
excluding input copies, image decoding and hashes. The untimed reference run
also captures the original RGB image before any lossy palette conversion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
import time

from PIL import Image


def cases():
    x = "YAMAGU32_YAMAGU34_2026019025900_x.cor"
    c = x.replace("_x.cor", "_c.cor")
    for name, options in {
        "delay": "--plot",
        "frequency": "--plot --frequency",
        "loop": "--plot --loop 5 --length 32",
        "dynamic": "--dynamic-spectrum",
        "raw": "--raw-visibility",
        "rfi": "--rfi histogram count:2 bins:64",
        "spectrum": "--spectrum",
        "add": "--add-plot --loop 5",
        "bandpass": "--bandpass-table",
        "allan": "--allan-deviance --loop 5",
        "wwz": "--wwz --loop 15",
        "uv": "--uv 1",
        "maser": "--maser off:linear band:10-100",
        "fold": "--folding period:4",
        "uptime": "--uptimeplot",
        "imaging": "--imaging",
        "frmap": "--fringe-rate-map",
        "cumulate": "--cumulate 2",
        "inbeam": "--in-beam",
        "acel": "--search acel --loop 5",
        "mask": "--plot --drange -4 4 --rrange -0.1 0.1 --mask 1 2 0 0.1",
    }.items():
        length = [] if "--length" in options else ["--length", "16"]
        yield name, ["--input", x, *length, *options.split()]
    yield "raw_long", ["--input", "ORTN_GMRT1_2025134120143_J0953+0755_T64.cor", "--length", "4096",
                       "--raw-visibility"]
    yield "spike", ["--input", "YAMAGU32_YAMAGU34_2026155123000_c.cor", "--length", "16",
                    "--spike34", "YAMAGU34_YAMAGU34_2026155123000_c.cor"]
    yield "msb", ["--rate-padding", "1", "--multi-sideband", c, "-1", "0", x, "-1", "0"]
    yield "phase", ["--phase-reference", "hybrid", x, x, "8", "8", "5"]


def capture_before_quantization(root, env):
    # Only the untimed run uses this wrapper. The real pngquant still runs.
    exe = shutil.which("pngquant")
    if not exe:
        return  # The original fallback is lossless.
    wrapper = root / "pngquant"
    wrapper.write_text("""#!/usr/bin/env python3
import os, shutil, sys
shutil.copyfile(sys.argv[-1], sys.argv[-1] + ".original")
os.execv(os.environ["REAL_PNGQUANT"], sys.argv)
""")
    wrapper.chmod(0o700)
    env.update(REAL_PNGQUANT=exe, PATH=str(root) + os.pathsep + env["PATH"])


def run(binary, args, reference=False):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, HOME=tmp, RAYON_NUM_THREADS="4")
        env.pop("FRINZ_PNG_MODE", None)
        if reference:
            capture_before_quantization(root, env)
        for name in set(args):
            if name.endswith(".cor"):
                shutil.copyfile(Path("cor") / name, root / name)
        start = time.perf_counter()
        result = subprocess.run([binary, *args], env=env, cwd=root, capture_output=True, timeout=240)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if result.returncode:
            raise RuntimeError(f"{binary} {args}: {result.stderr.decode(errors='replace')}")
        pixels = {}
        size = 0
        for path in sorted(root.rglob("*.png")):
            size += path.stat().st_size
            original = path.with_suffix(".png.original")
            with Image.open(original if original.exists() else path) as image:
                digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                pixels[str(path.relative_to(root))] = [*image.size, digest]
        if not pixels:
            raise RuntimeError(f"No graphs for {args}")
        return elapsed_ms, size, pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--case", choices=dict(cases()), help="Measure only the selected plot")
    options = parser.parse_args()
    if options.runs < 1:
        parser.error("--runs must be positive")
    binaries = [options.old.resolve(), options.new.resolve()]
    selected = [(n, a) for n, a in cases() if not options.case or options.case == n]
    inputs = sorted({arg for _, args in selected for arg in args if arg.endswith(".cor")})
    report = {"binary_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries],
              "input_sha256": {name: hashlib.sha256((Path("cor") / name).read_bytes()).hexdigest()
                               for name in inputs}, "cases": {}}
    totals = [0.0, 0.0]
    sizes = [0, 0]
    count = 0
    print("case        PNG    old_ms    new_ms  speedup")
    for name, args in selected:
        _, _, reference = run(binaries[0], args, reference=True)
        times = [[], []]
        byte_counts = [0, 0]
        for i in range(options.runs):
            for index in ((1, 0) if i % 2 else (0, 1)):
                elapsed, size, pixels = run(binaries[index], args)
                if pixels.keys() != reference.keys() or (index == 1 and pixels != reference):
                    changed = sorted(k for k in pixels.keys() | reference.keys()
                                     if pixels.get(k) != reference.get(k))
                    raise RuntimeError(f"{name}: image mismatch {changed}")
                times[index].append(elapsed)
                byte_counts[index] = size
        old, new = map(median, times)
        print(f"{name:11} {len(reference):3} {old:9.2f} {new:9.2f} {old/new:7.2f}x", flush=True)
        report["cases"][name] = dict(args=args, ms=[[round(t, 3) for t in row] for row in times],
                                     bytes=byte_counts, rgb_sha256=reference)
        count += len(reference)
        for index in range(2):
            totals[index] += median(times[index])
            sizes[index] += byte_counts[index]
    print(f"total       {count:3} {totals[0]:9.2f} {totals[1]:9.2f} {totals[0]/totals[1]:7.2f}x")
    print(f"PNG bytes: {sizes[0]} -> {sizes[1]}")
    options.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

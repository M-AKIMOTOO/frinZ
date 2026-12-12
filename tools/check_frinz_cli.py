"""Run from the repository root: python3 tools/check_frinz_cli.py OLD NEW REPORT.json"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(binary, args):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        home = root / "home"
        home.mkdir()
        local = []
        for arg in args:
            if Path(arg).is_absolute():
                target = root / Path(arg).name
                if not target.exists():
                    shutil.copyfile(arg, target)
                arg = target.name
            local.append(arg)
        if "--norm-acf" in local and "2026155123000" in local[1]:
            for path in Path("cor").glob("*2026155123000_c.cor"):
                shutil.copyfile(path, root / path.name)
        if "scan.txt" in local:
            (root / "scan.txt").write_text("2026/019 02:59:00 16 0.25 0.01\n")
        if "generated.npz" in local:
            subprocess.run([binary, *local[:4], "--bandpass-table"], cwd=root,
                           env=dict(os.environ, HOME=str(home)), capture_output=True, check=True)
            shutil.copyfile(next(root.rglob("*bptable*.npz")), root / "generated.npz")
        result = subprocess.run([binary, *local], cwd=root, capture_output=True,
                                env=dict(os.environ, HOME=str(home), RAYON_NUM_THREADS="4"),
                                timeout=240)
        files = {str(p.relative_to(root)): digest(p.read_bytes())
                 for p in sorted(root.rglob("*")) if p.is_file() and home not in p.parents and str(p.relative_to(root)) not in local}
        return dict(status=result.returncode, stdout=digest(result.stdout),
                    stderr=digest(result.stderr), files=files,
                    diagnostic=result.stderr.decode(errors="replace")[-300:] if result.returncode else "")


def cases():
    inputs = sorted(Path("cor").resolve().glob("*.cor"))
    for path in inputs:
        yield ["--input", str(path), "--length", "16", "--output"]
    data = str(next(p for p in inputs if "2026019025900_x" in p.name))
    base = ["--input", data, "--length", "16"]
    for mode in "peak deep deep2 coherent group-delay fringe rate acel".split():
        yield base + ["--search", mode, "--output"]
    for option in """
--skip 1 --loop 2 --stfft 4 --output
--rfi 1,3 --output
--rfi histogram count:2 bins:64 --output
--plot --rate-padding 2
--output-plane
--fits
--frequency --output
--cor2bin
--spectrum
--npz --output
--delay-correct 1 --rate-correct 0.01 --acel-correct 0.001 --jerk-correct 0.0001 --snap-correct 0.00001 --output
--scan-correct missing.csv
--spike34 missing.cor
--drange -4 4 --rrange -0.1 0.1 --mask 1 2 0 0.1 --output
--frequency --frange 1 10
--cumulate 2
--add-plot --loop 3
--wwz --loop 3
--header
--fft-rebin 128
--inband 16
--in-beam
--search deep --iter 2 --cpu 2
--dynamic-spectrum
--bandpass missing.npz
--contamination
--contamination-subtract missing.npz
--norm-acf
--bandpass-table
--flagging pp 2 3 --output
--allan-deviance --loop 3
--raw-visibility
--uv 1
--fringe-rate-map
--maser off:linear band:10-100
--folding period:4
--multi-sideband missing.cor missing.npz 0 missing.cor missing.npz 0
--uptimeplot
--imaging
""".strip().splitlines():
        yield base + option.split()
    yield base + ["--scan-correct", "scan.txt", "--output"]
    yield base + ["--bandpass", "generated.npz", "--output"]
    pair = next(p for p in inputs if "32_YAMAGU34_2026155123000" in p.name)
    auto = next(p for p in inputs if "34_YAMAGU34_2026155123000" in p.name)
    yield ["--input", str(pair), "--length", "16", "--norm-acf"]
    yield ["--input", str(pair), "--length", "16", "--spike34", str(auto)]
    yield ["--plot", "--frequency", "--rate-padding", "1", "--multi-sideband", data.replace("_x.cor", "_c.cor"), "-1", "0", data, "-1", "0"]
    yield ["--phase-reference", "hybrid", data, data, "8", "8", "5"]
    yield ["--input", data, "--mkcor", "--delay-correct", "0.25"]
    yield ["--phase-reference", "hybrid", data, data, "16", "16", "1"]
    yield ["--closure-phase", data, data, data]
    for flag in ["--detail", "--history", "--help", "--version"]:
        yield [flag]


if __name__ == "__main__":
    old, new, report = map(Path, sys.argv[1:])
    binaries = [old.resolve(), new.resolve()]
    rows = []
    def compare(args):
        return args, [run(binary, args) for binary in binaries]
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(compare, cases()))
    for args, (a, b) in results:
        rows.append(dict(args=args, old=a, new=b))
        if a != b or b["status"]:
            print(*args[4:] or args[:1], a["status"], b["status"],
                  [k for k in a if a[k] != b[k]], b["diagnostic"][:65], flush=True)
    # The original build hangs while drawing the default MSB plot. Its
    # completed binary output can also be checked against a saved SHA-256.
    msb_args = next(row["args"][2:] for row in rows if row["args"][:2] == ["--plot", "--frequency"])
    msb = run(binaries[1], msb_args)
    msb_cor = [v for k, v in msb["files"].items() if k.endswith("_msbc2x.cor")]
    msb_ok = (msb["status"] == 0 and len(msb_cor) == 1
              and any(k.endswith(".png") for k in msb["files"]))
    if os.getenv("MSB_SHA256"):
        msb_ok = msb_ok and msb_cor == [os.environ["MSB_SHA256"]]
    Path(report).write_text(json.dumps(dict(binaries=[digest(p.read_bytes()) for p in binaries],
        inputs={p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
                for p in sorted(Path("cor").glob("*.cor"))}, cases=rows, msb_args=msb_args, msb=msb), indent=2))
    def expected_status(args):
        missing = any(x.startswith("missing.") for x in args)
        invalid = ("--closure-phase" in args or ("--phase-reference" in args and args[-1] == "1")
                   or ("--norm-acf" in args and "2026155123000" not in args[1]))
        return int(missing or invalid)

    print(len(rows), "comparisons,", sum(len(row["new"]["files"]) for row in rows), "files")
    sys.exit(not msb_ok or any(row["old"] != row["new"]
             or row["new"]["status"] != expected_status(row["args"]) for row in rows))

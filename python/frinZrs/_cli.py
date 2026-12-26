"""Run file-based workflows with the Rust command-line implementation."""

import os
import shlex
import subprocess
import sys


def _arguments(args):
    if args is None:
        return []
    if isinstance(args, str) and (args.startswith("-") or args.split(maxsplit=1)[:1] == ["frinZ"]):
        args = shlex.split(args)
    if isinstance(args, (str, os.PathLike)):
        return ["--input", os.fspath(args)]
    args = [str(arg) for arg in args]
    return args[1:] if args[:1] == ["frinZ"] else args


def run(
    args=None,
    *,
    executable=None,
    capture_output=False,
    text=True,
    check=True,
    cwd=None,
    env=None,
    timeout=None,
    **options,
):
    """Run the packaged frinZ CLI. Return subprocess.CompletedProcess.

    run("data.cor", length=64, search="peak", plot=True)
    run("frinZ --input data.cor --length 64 --search peak --plot")
    run(["--input", "data.cor", "--header"], capture_output=True)

    Keywords become CLI options, e.g. noise_stat=True -> --noise-stat.
    Pass a tuple for multiple values, e.g. drange=(-10, 10).
    """
    argv = _arguments(args)
    for key, value in options.items():
        if value is False or value is None:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is True:
            continue
        if key == "rfi" and isinstance(value, (tuple, list)):
            if len(value) == 2 and all(isinstance(v, int) for v in value):
                value = [value]
            value = [",".join(map(str, v)) if isinstance(v, (tuple, list)) else v for v in value]
        if isinstance(value, dict):
            value = [f"{k}:{v}" for k, v in value.items()]
        if not isinstance(value, (tuple, list)):
            value = [value]
        argv.extend(str(v) for v in value)
    command = [executable] if executable else [sys.executable, "-m", "frinZrs"]
    return subprocess.run(
        [*command, *argv],
        check=check,
        capture_output=capture_output,
        text=text,
        cwd=cwd,
        env=env,
        timeout=timeout,
    )


def plot(path, **options):
    """Save the CLI diagnostic plot. Use search=True for a peak search."""
    return run(path, plot=True, **options)


def stfft(path, length, hop, **options):
    """Slide a window of length sectors by hop sectors."""
    return run(path, length=length, stfft=hop, **options)


def noise_stat(path, **options):
    """Write per-scan delay/rate noise statistics."""
    return run(path, noise_stat=True, **options)


def inband(path, mhz, **options):
    """Analyze subbands of width mhz."""
    return run(path, inband=mhz, **options)


def mkcor(path, **options):
    """Write a corrected .cor with the CLI, e.g. mkcor(path, delay=1, rate=0.01)."""
    return run(path, mkcor=True, **options)


def uv(path, mode=1, **options):
    """Plot UV coverage (0 planar, 1 three-dimensional)."""
    return run(path, uv=mode, **options)


def dynamic_spectrum(path, **options):
    """Write the time-frequency spectrum and delay waterfall."""
    return run(path, dynamic_spectrum=True, **options)


def closure_phase(a, b, c, **options):
    """Compute the closure phase for three baseline files."""
    return run(closure_phase=(a, b, c), **options)


def phase_reference(cal, target, mode="poly2", *, lengths=None, **options):
    """Phase-reference a target. Optional lengths=(cal_length, target_length, loops)."""
    return run(phase_reference=(mode, cal, target, *(lengths or ())), **options)


def imaging(path, params=True, **options):
    """Make a synthesis image with optional CLI key:value parameters."""
    return run(path, imaging=params, **options)


def folding(path, params, **options):
    """Fold visibilities with CLI ephemeris parameters."""
    return run(path, folding=params, **options)


def maser(path, params, **options):
    """Make a maser spectrum with CLI parameters."""
    return run(path, maser=params, **options)


def frmap(path, params=True, **options):
    """Build a fringe-rate map."""
    return run(path, fringe_rate_map=params, **options)

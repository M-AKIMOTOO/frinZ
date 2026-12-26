"""CLI child process. Rust handles --help, --version and exit codes here."""

import sys

from . import _native


if __name__ == "__main__":
    try:
        _native.cli_main(["frinZ", *sys.argv[1:]])
    except ValueError as exc:
        sys.exit(f"Error: {exc}")

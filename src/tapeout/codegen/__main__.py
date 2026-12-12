"""CLI entrypoint for `python -m tapeout.codegen`."""

from __future__ import annotations

import sys

from tapeout.codegen.generate import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

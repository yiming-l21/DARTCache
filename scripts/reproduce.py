#!/usr/bin/env python3
from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS = {
    "ot_rf": "dartcache.methods.ot_rf.runner",
    "rf_inversion": "dartcache.methods.rf_inversion.runner",
}


def main() -> None:
    if len(sys.argv) < 2:
        methods = ", ".join(sorted(METHODS))
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} <{methods}> [stage] [args...]")
    method = sys.argv[1]
    module_name = METHODS.get(method)
    if module_name is None:
        raise SystemExit(f"Unknown DARTCache method: {method}. Valid methods: {', '.join(sorted(METHODS))}")
    method_args = sys.argv[2:]
    if not method_args or method_args[0].startswith("-"):
        method_args = ["all", *method_args]
    sys.argv = [sys.argv[0], *method_args]
    importlib.import_module(module_name).main()


if __name__ == "__main__":
    main()

"""Compare freshly produced experiment results with a saved baseline.

Usage:
    python experiments/check_reproducible.py --baseline /tmp/baseline_results --current results

Rules:
- every ``results/*.json`` except ``summary.json`` must match its baseline:
  strings/bools/ints exactly, floats within ``--tolerance`` (default 1e-6,
  because BLAS/library versions may differ in the last bits);
- ``summary.json`` is compared on ``headline`` strings only (it also records
  wall-clock seconds, which are not deterministic);
- exit code 0 = reproducible, 1 = drift detected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, List, Tuple


def _compare(a: Any, b: Any, path: str, tol: float, out: List[str]) -> None:
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            out.append(f"{path}: {a!r} != {b!r}")
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
            return
        out.append(f"{path}: {a!r} != {b!r}")
        return
    if isinstance(a, str) and isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: missing on one side")
                continue
            _compare(a[k], b[k], f"{path}.{k}", tol, out)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f"{path}[{i}]", tol, out)
        return
    if a != b:
        out.append(f"{path}: {a!r} != {b!r}")


def compare_dirs(baseline: Path, current: Path, tol: float = 1e-6) -> List[str]:
    problems: List[str] = []
    for base_file in sorted(baseline.glob("*.json")):
        name = base_file.name
        cur_file = current / name
        if not cur_file.exists():
            problems.append(f"{name}: missing in current results")
            continue
        base = json.loads(base_file.read_text(encoding="utf-8"))
        cur = json.loads(cur_file.read_text(encoding="utf-8"))
        if name == "summary.json":
            for exp in sorted(set(base) | set(cur)):
                b = base.get(exp, {}).get("headline")
                c = cur.get(exp, {}).get("headline")
                if b != c:
                    problems.append(f"summary.json[{exp}].headline: {b!r} != {c!r}")
            continue
        _compare(base, cur, name, tol, problems)
    return problems


def main(argv: Tuple[str, ...] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args(argv)

    problems = compare_dirs(args.baseline, args.current, args.tolerance)
    if problems:
        print(f"[drift] {len(problems)} difference(s) detected:")
        for p in problems[:50]:
            print("  -", p)
        return 1
    print("[ok] results are reproducible within tolerance", args.tolerance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
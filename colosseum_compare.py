# SPDX-License-Identifier: LicenseRef-Ronin-Individual-Free-Company-Paid
"""Compare already-recorded matched benign evaluations without running a model."""
import argparse
import json
import math
from pathlib import Path
import statistics

from colosseum_merge import regular_input, require_digest

MAX_RECEIPT = 1024**2


def load_receipt(path):
    with regular_input(path) as (f, size):
        if size > MAX_RECEIPT:
            raise ValueError("evaluation receipt is too large")
        data = f.read(MAX_RECEIPT + 1)
        if len(data) > MAX_RECEIPT:
            raise ValueError("evaluation receipt is too large")
    return json.loads(data)


def validate(receipt):
    if not isinstance(receipt, dict) or receipt.get("schema") != "colosseum.evaluation/1":
        raise ValueError("invalid evaluation schema")
    if receipt.get("classification") not in ("synthetic", "user-recorded"):
        raise ValueError("invalid evaluation classification")
    for field in ("fixture_sha256", "checkpoint_sha256"):
        if type(receipt.get(field)) is not str:
            raise ValueError("missing hash")
        require_digest(receipt[field])
    cases = receipt.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 4096:
        raise ValueError("invalid case count")
    seen = set()
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError("invalid case")
        key = row.get("id")
        ms = row.get("duration_ms")
        if type(key) is not str or not 1 <= len(key) <= 256 or key in seen:
            raise ValueError("invalid or duplicate case identifier")
        if type(row.get("passed")) is not bool or type(ms) not in (int, float):
            raise ValueError("invalid case result")
        if not 0 <= ms <= 86_400_000 or not math.isfinite(ms):
            raise ValueError("invalid duration")
        seen.add(key)
    return seen


def compare(a, b):
    keys_a, keys_b = validate(a), validate(b)
    if (keys_a != keys_b or a["fixture_sha256"] != b["fixture_sha256"]
            or a["classification"] != b["classification"]):
        raise ValueError("paired receipts do not name the same evaluation")
    return {
        "classification": a["classification"],
        "fixture_sha256": a["fixture_sha256"],
        "warning": "Supplied results only. Not independent proof or a model safety verdict.",
        "arms": {name: {
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "cases": len(keys_a),
            "passed": sum(row["passed"] for row in receipt["cases"]),
            "median_ms": statistics.median(row["duration_ms"] for row in receipt["cases"]),
        } for name, receipt in (("a", a), ("b", b))},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    args = p.parse_args(argv)
    try:
        print(json.dumps(compare(load_receipt(args.a), load_receipt(args.b)), sort_keys=True))
    except (OSError, ValueError, RecursionError) as error:
        p.exit(1, f"comparison refused: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

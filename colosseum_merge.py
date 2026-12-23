# SPDX-License-Identifier: LicenseRef-Ronin-Individual-Free-Company-Paid
"""Hash-pinned, tensor-only convex interpolation for small checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from contextlib import contextmanager

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

MAX_FILE_BYTES = 256 * 1024**2
MAX_HEADER_BYTES = 4 * 1024**2
MAX_TENSOR_VALUES = 8 * 1024**2
CHUNK = 1024**2
VERSION = "0.1.0"
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)


def require_digest(s: str) -> str:
    if not DIGEST.fullmatch(s):
        raise ValueError("expected exactly 64 lowercase hex characters for SHA-256")
    return s


@contextmanager
def regular_input(path: Path):
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("a platform with O_NOFOLLOW is required")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("input must be a regular file")
        yield src, info.st_size


def snapshot(path: Path, dst: Path, expected: str) -> None:
    if path.suffix != ".safetensors":
        raise ValueError("only .safetensors inputs are accepted")
    digest = hashlib.sha256()
    with regular_input(path) as (src, size), dst.open("xb") as out:
        if not 8 <= size <= MAX_FILE_BYTES:
            raise ValueError("input is outside the supported size limit")
        remaining = size
        while remaining:
            chunk = src.read(min(CHUNK, remaining))
            if not chunk:
                raise ValueError("input changed while being copied")
            out.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        if src.read(1):
            raise ValueError("input changed while being copied")
    if not hmac.compare_digest(digest.hexdigest(), expected):
        raise ValueError("input SHA-256 mismatch")
    with dst.open("rb") as f:
        header_bytes = int.from_bytes(f.read(8), "little")
        if not 0 < header_bytes <= min(MAX_HEADER_BYTES, size - 8):
            raise ValueError("invalid or oversized SafeTensors header")

        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate SafeTensors header key")
                result[key] = value
            return result

        header = json.loads(f.read(header_bytes), object_pairs_hook=unique_pairs)
        if not isinstance(header, dict):
            raise ValueError("invalid SafeTensors header")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(left: Path, right: Path, output: Path, left_sha256: str,
          right_sha256: str, right_fraction: float) -> dict:
    left, right, output = (Path(p) for p in (left, right, output))
    require_digest(left_sha256)
    require_digest(right_sha256)
    if not math.isfinite(right_fraction) or not 0 <= right_fraction <= 1:
        raise ValueError("right fraction must be finite and between 0 and 1")
    if output.suffix != ".safetensors":
        raise ValueError("output name must end in .safetensors")
    if output.exists() or output.is_symlink():
        raise FileExistsError("output already exists")
    with tempfile.TemporaryDirectory(prefix=".colosseum-", dir=output.parent) as tmp:
        work = Path(tmp)
        a_path, b_path, result = (work / x for x in ("a", "b", "out"))
        snapshot(left, a_path, left_sha256)
        snapshot(right, b_path, right_sha256)
        out = {}
        with safe_open(a_path, framework="numpy") as a, safe_open(b_path, framework="numpy") as b:
            keys = sorted(a.keys())
            if not keys or keys != sorted(b.keys()):
                raise ValueError("tensor key sets must be identical and nonempty")
            for key in keys:
                av, bv = a.get_slice(key), b.get_slice(key)
                typ = av.get_dtype()
                shape = av.get_shape()
                if typ not in {"F16", "F32", "F64"} or typ != bv.get_dtype():
                    raise ValueError("tensor dtype mismatch or unsupported dtype")
                if shape != bv.get_shape() or math.prod(shape) > MAX_TENSOR_VALUES:
                    raise ValueError("tensor shape mismatch or per-tensor size limit exceeded")
                x, y = a.get_tensor(key), b.get_tensor(key)
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError("non-finite input tensor")
                if right_fraction in (0, 1):
                    out[key] = np.array(x if right_fraction == 0 else y, copy=True, order="C")
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        acc = x.astype(np.float64) * (1 - right_fraction)
                        acc += y.astype(np.float64) * right_fraction
                        value = np.array(acc, dtype=x.dtype, copy=True, order="C")
                    if not np.isfinite(value).all():
                        raise ValueError("non-finite output tensor")
                    out[key] = value
        metadata = {
            "colosseum_version": VERSION,
            "left_sha256": left_sha256, "right_sha256": right_sha256,
            "right_fraction": repr(right_fraction), "format": "pt",
        }
        save_file(out, result, metadata=metadata)
        with safe_open(result, framework="numpy") as check:
            if sorted(check.keys()) != keys or check.metadata() != metadata:
                raise ValueError("output readback failed")
        digest = file_hash(result)
        os.link(result, output, follow_symlinks=False)  # Same directory tree; never overwrite.
        return {
            "schema": "colosseum.merge-receipt/1",
            "algorithm": "linear-convex", "version": VERSION,
            "left_sha256": left_sha256, "right_sha256": right_sha256,
            "right_fraction": right_fraction, "output_sha256": digest,
            "tensors": len(keys),
        }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--left-sha256", required=True)
    p.add_argument("--right-sha256", required=True)
    p.add_argument("--right-fraction", type=float, required=True)
    p.add_argument("--compatible-lineage-confirmed", required=True, action="store_true",
                   help="confirm publisher ancestry, architecture, tokenizer and merge rights")
    args = p.parse_args(argv)
    try:
        receipt = merge(args.left, args.right, args.output, args.left_sha256,
                        args.right_sha256, args.right_fraction)
    except (OSError, ValueError, OverflowError, RecursionError, SafetensorError) as error:
        p.exit(1, f"merge refused: {error}\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

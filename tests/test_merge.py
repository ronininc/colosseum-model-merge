# SPDX-License-Identifier: LicenseRef-Ronin-Individual-Free-Company-Paid
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load_file, save_file

from colosseum_merge import file_hash, main, merge
from colosseum_compare import compare


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        p = Path(self.work.name)
        self.a, self.b, self.out = [p / (n + ".safetensors") for n in "abc"]
        save_file({"x": np.array([2, 4], dtype=np.float32)}, self.a)
        save_file({"x": np.array([6, 8], dtype=np.float32)}, self.b)

    def run_merge(self, weight=.25, left_hash=None):
        return merge(self.a, self.b, self.out, left_hash or file_hash(self.a),
                     file_hash(self.b), weight)

    def reject(self, pattern, **kw):
        with self.assertRaisesRegex(ValueError, pattern):
            self.run_merge(**kw)
        self.assertFalse(self.out.exists())
        self.assertEqual(len(list(self.out.parent.glob(".colosseum-*"))), 0)

    def test_interpolation_and_receipt(self):
        receipt = self.run_merge()
        np.testing.assert_array_equal(load_file(self.out)["x"], [3, 5])
        self.assertEqual(receipt["output_sha256"], file_hash(self.out))
        self.assertEqual(receipt["left_sha256"], file_hash(self.a))

    def test_hash_mismatch(self):
        self.reject("SHA-256 mismatch", left_hash="0"*64)

    def test_keys(self):
        save_file({"y": np.array([1, 2], dtype=np.float32)}, self.b)
        self.reject("key sets")

    def test_shapes(self):
        save_file({"x": np.array([[1, 2]], dtype=np.float32)}, self.b)
        self.reject("shape mismatch")

    def test_dtype(self):
        save_file({"x": np.array([1, 2], dtype=np.float64)}, self.b)
        self.reject("dtype mismatch")

    def test_nonfinite_extrapolation_and_input(self):
        self.reject("right fraction", weight=float("nan"))
        self.reject("right fraction", weight=-.1)
        save_file({"x": np.array([float("nan"), 1], dtype=np.float32)}, self.b)
        self.reject("non-finite input", weight=0)

    def test_no_overwrite(self):
        self.out.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self.run_merge()
        self.assertEqual(self.out.read_bytes(), b"existing")

    def test_duplicate_header_refused(self):
        raw = b'{"x":{},"x":{}}'
        self.b.write_bytes(len(raw).to_bytes(8, "little") + raw)
        self.reject("duplicate")

    def test_symlink_input_refused(self):
        real = self.a.with_name("actual.safetensors")
        self.a.rename(real)
        self.a.symlink_to(real)
        with self.assertRaises(OSError):
            self.run_merge()
        self.assertFalse(self.out.exists())

    def test_cli_requires_operator_confirmation(self):
        args = [str(x) for x in (self.a, self.b, self.out)] + [
            "--left-sha256", file_hash(self.a), "--right-sha256", file_hash(self.b),
            "--right-fraction", "0.25"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(args)
        self.assertFalse(self.out.exists())
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(args + ["--compatible-lineage-confirmed"]), 0)
        self.assertIn(file_hash(self.out), stdout.getvalue())


class CompareTests(unittest.TestCase):
    def receipt(self):
        return {"schema": "colosseum.evaluation/1", "fixture_sha256": "a"*64,
                "classification": "synthetic", "checkpoint_sha256": "b"*64,
                "cases": [{"id": "one", "passed": True, "duration_ms": 12}]}

    def test_offline_paired_arms(self):
        a, b = self.receipt(), self.receipt()
        b["cases"][0]["passed"] = False
        r = compare(a, b)
        self.assertEqual(r["arms"]["a"]["passed"], 1)
        self.assertEqual(r["arms"]["b"]["passed"], 0)
        self.assertEqual(r["classification"], "synthetic")

    def test_mismatch(self):
        a, b = self.receipt(), self.receipt()
        b["fixture_sha256"] = "c"*64
        with self.assertRaisesRegex(ValueError, "same evaluation"):
            compare(a, b)

    def test_duplicate_or_invalid_observation(self):
        a, b = self.receipt(), self.receipt()
        b["cases"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(a, b)
        b = self.receipt()
        b["cases"][0]["duration_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid duration"):
            compare(a, b)


if __name__ == "__main__":
    unittest.main()

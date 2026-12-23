# Colosseum Model Merge

A small offline tool for blending two **compatible, hash-verified SafeTensors checkpoints** and comparing already-recorded benign evaluations. This is a new standalone merge utility, not a release of the Studio's private dispatch or inference stack.

## Install and test

On macOS or Linux, with Python 3.10+:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
```

Installing Python dependencies may use the network. Both commands below operate on local files and make no network requests. The tests generate their own small matrices into temporary files; no pretrained weights are included.

## Blend two related checkpoints

Get each expected SHA-256 from a trusted publisher or independently verified release manifest. A hash calculated only from the file you just downloaded cannot tell you whether it matches the publisher's release.

```sh
colosseum-model-merge left.safetensors right.safetensors blended.safetensors \
  --left-sha256 "$TRUSTED_LEFT_SHA256" --right-sha256 "$TRUSTED_RIGHT_SHA256" \
  --right-fraction 0.25 --compatible-lineage-confirmed > blend-receipt.json
```

This calculates `0.75 × left + 0.25 × right`, using float64 intermediates and returning each tensor in its original floating-point dtype. The receipt records both input hashes, fraction, output hash, algorithm version and tensor count. The output is not overwritten, and it is only linked into place after the serializer's output can be reopened. Use a trusted local output directory.

You must verify that both models descend from the same compatible base, use the same architecture and tokenizer/vocabulary ordering, and have terms that permit derivation. Identical tensor names, shapes and dtypes are necessary but don't establish those facts. This first release handles a single file per input (up to 256 MiB each), unquantized F16/F32/F64 arrays only, and a fixed per-tensor cap. Peak RAM is higher than the file size. No sharded, GGUF, adapter-only, pickle, configuration, or tokenizer files are loaded or generated. If you encounter a mismatch, obtain a fresh, verified artifact instead of bypassing the check.

## Compare recorded benign tests

Record the same named tests against each model, pin the evaluation definition, and save one JSON receipt per model. Use `synthetic` only for a mock or generated test receipt; use `user-recorded` for actual observations. The two receipts must agree on classification, evaluation SHA-256, and unique case IDs. This is a compact schema example, not a report from a run:

```json
{
  "schema": "colosseum.evaluation/1",
  "classification": "synthetic",
  "fixture_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "checkpoint_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "cases": [{"id": "same-input-example", "passed": true, "duration_ms": 12}]
}
```

```sh
colosseum-compare left-evaluation.json right-evaluation.json
```

The command reports pass counts and median timings from supplied observations only. It does not execute models, validate that observations occurred, or certify model quality. Treat integrity and behavior separately: even a correctly hashed model or blend can have unsafe or degraded behavior.

## Provenance and license

The comparison command adapts the local Colosseum's paired-receipt workflow to an offline public schema. The merger is new; the existing Studio Colosseum evaluated configurations without a verified tensor merge path. The repository includes no private Studio runner, prompts, receipts, model assets, generated model artifacts, or third-party vendored code.

The original code and documentation in this repository are source-available under [these terms](LICENSE). Individuals can use them for anything, including products they sell. Companies need a paid written licence from Ronin Inc. Version 0.1.0 was released under Apache 2.0, and copies of it stay under Apache 2.0. Dependencies are separately licensed. Input and output checkpoints retain applicable model terms; this software license does not grant rights to download, merge, or distribute someone else's weights.

## Companion tool

[Colosseum Model Integrity](https://github.com/ronininc/colosseum-model-integrity) verifies publisher-pinned artifacts without loading model weights.

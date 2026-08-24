# License scope

This repository deliberately uses path-scoped licensing. There is no blanket
repository-wide MIT grant.

## MIT — `SPDX-License-Identifier: MIT`

The following project-authored software and machine configuration are licensed
under the [MIT License](LICENSES/MIT.txt):

- `scripts/**`
- `tests/**`
- `configs/**`
- `.github/workflows/**`
- `pyproject.toml` and `uv.lock`

Generated data embedded inside a code or configuration file does not gain
broader rights than the underlying source permits. Third-party dependencies are
governed by their own licenses.

## CC BY 4.0 — `SPDX-License-Identifier: CC-BY-4.0`

The following project-authored editorial and derived works are licensed under
[Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt):

- `README.md`, `DESIGN.md`, `SETUP.md`, `EVAL_REPORT.md`, `QWEN38_REPORT.md`
- `prompts/**`
- `results/aggregated/**` and `results/qwen38/aggregated/**`
- `figures/**`
- project-authored narrative files under `docs/**` and `release/*.md`
- `release/CLAIM_MATRIX.json` as an authored factual/organizational work

Attribution may be given as: “Qwen3.8 Speculative Decoding Benchmark,
kuotunyu, CC BY 4.0,” with a link to the repository and an indication of
changes.

## Historical 4,576-row dataset — CC BY 4.0 only

The seven legacy Tier A–F evidence files matching `results/raw/tier_*.jsonl`
contain exactly 4,576 rows and retain the CC BY 4.0 terms of the separately
published historical dataset. That license does **not** extend to Qwen3.8
Method-v2 raw evidence.

The two legacy smoke files (`results/raw/smoke*.jsonl`) are not part of that
4,576-row dataset and follow the raw-output notice below.

## Raw model outputs — public research evidence notice

The files below are made publicly inspectable as benchmark evidence, but the
repository owner applies no additional blanket copyright license to their model
output content:

- `results/qwen38/raw/**`
- `results/raw/smoke*.jsonl`

Upstream model terms, prompt/input rights, third-party rights, and applicable
law continue to govern. Public availability is not a warranty of ownership or
permission for every downstream use. The transformation manifest and factual
provenance metadata describe the evidence copy; they do not relicense the raw
content.

## External artifacts and third-party material

Qwen model weights/GGUFs, llama.cpp source and binaries, and downloaded runtime
artifacts are not included. Their referenced licenses do not license this
repository, and this repository's licenses do not license them. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

When a file contains clearly identified third-party material, that material
remains under its stated upstream terms regardless of the directory default.
If a scope rule appears ambiguous, treat the narrower grant as controlling and
open an issue before redistribution.

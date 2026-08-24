# Qwen3.8 Speculative Decoding Benchmark

Reproducible RTX 4090 evidence for Qwen3.8-27B Q4_K_M with native MTP,
n-gram self-speculation, and Method-v2 bridge baselines. The repository has a
[path-scoped license](LICENSE_SCOPE.md): it is **not** licensed as one blanket
MIT package, and model weights are not included.

| Benchmark contract | Pinned value |
|---|---|
| Hardware | 1× NVIDIA GeForce RTX 4090, 24 GB |
| Runtime | WSL2, CUDA; llama.cpp `b10588` / `70adb1b4cea5ee39f867792c78dc59320921eda7` |
| Target | Qwen3.8-27B `Q4_K_M`, GGUF SHA-256 `e103abf9…6bca52b` |
| Methods | baseline, native MTP (`n_max=3`), n-gram self-speculation |
| Formal evidence | **1,776/1,776** expected cells passed |
| Main matrix | 8K context, 4 tasks × 16 prompts × 3 epochs |
| Context probe | 16K and 32K, 1 prompt per task × 3 epochs |
| Evidence class | `sanitized_publication_copy` |

## Headline results

MTP speedup is the paired per-prompt median candidate/base decode throughput
ratio. Confidence intervals use 10,000 fixed-seed prompt bootstraps.

| 8K task | Native MTP speedup | Pooled acceptance |
|---|---:|---:|
| Code | **2.727×** | 97.9% |
| JSON extraction | **2.709×** | 99.3% |
| Traditional Chinese creative writing | **1.447×** | 34.4% |
| English → Traditional Chinese translation | **1.721×** | 47.0% |

Native MTP used about **860 MiB more loaded VRAM** than the 8K baseline
(19,595 vs 18,735 MiB task medians). It is embedded in the single Qwen3.8 GGUF;
there is no separate MTP draft artifact. N-gram proposal coverage was strongly
content-dependent: code benefited, while several task/config combinations
produced legitimate 0/0 proposal counts.

## What the evidence does—and does not—show

The formal gate proves that every scheduled request cell has exactly one usable
success, positive latency/throughput, the required comparison pairs, and the
documented structural checks. It supports single-machine feasibility at 8K,
16K, and 32K under the pinned configuration.

It does **not** establish per-layer GPU residency. Launches requested full GPU
offload with `-ngl 999`, Q8 KV, `--fit off`, and no partial/CPU-fallback setting,
and completed within observed VRAM, but startup `offloaded X/X layers` lines
were not retained. It also does not establish semantic quality, factual or
functional correctness, hardware/engine generalization, or robust long-context
generalization. The 16K/32K probe has only one constructed prompt per task.

## Reproduce the evidence analysis (CPU only)

Python 3.10+ and [uv](https://docs.astral.sh/uv/) are required. No model, GPU,
or inference server is needed to verify the committed evidence.

```bash
uv sync --locked --extra analysis --extra dev
uv run python -m pytest -p no:cacheprovider -q
uv run ruff check .
uv run python -m compileall -q scripts tests
uv run python scripts/build_publication_copy.py verify-transformation --repo .
uv run python scripts/build_publication_copy.py verify-publication --repo .
uv run python scripts/verify_publication.py
uv run python scripts/analyze_extension.py
git diff --exit-code -- results/qwen38/aggregated
```

The analyzer must print `completion gate: True`; recomputed files under
`results/qwen38/aggregated/` must remain byte-identical.

## Evidence layout

- `results/qwen38/raw/qwen38_{core,bridge,context}.jsonl` — the three formal
  Method-v2 inputs selected by `configs/qwen38_canonical_sources.json`.
- `results/qwen38/raw/*attempt-failed*.jsonl` and `qwen38_smoke.jsonl` —
  diagnostic evidence, never globbed into formal analysis.
- `results/qwen38/aggregated/` — deterministic analyzer outputs.
- `QWEN38_REPORT.md` — full TTFT, decode tok/s, acceptance, VRAM, context,
  quality-boundary, failure, and retry analysis.
- `results/raw/`, `results/aggregated/`, `EVAL_REPORT.md`, and `figures/` —
  legacy Tier A–F historical evidence. It is not pooled with Method-v2 results.
- `release/` — publication, transformation, claim, privacy, license, and
  checklist records.

## Method-v2 comparisons

The Qwen3-8B and Qwen3-14B bridge is the direct comparison anchor because it
uses the same llama.cpp build and Method-v2 runner as Qwen3.8. The older Tier
A–F results remain useful historical evidence, but engine/method differences
make pooled numeric comparison invalid. See [QWEN38_REPORT.md](QWEN38_REPORT.md)
for the full tables and [DESIGN.md](DESIGN.md) for the decoding model.

## Sanitized publication evidence boundary

The private canonical worktree is not part of this repository or its Git
history. Public raw JSONL was parsed row-by-row and received one deterministic
substitution only in allowlisted local-path fields:
`/home/benchmark-user` is a portable placeholder for the original local home
prefix. `run_id`, output, timings, counters, launch flags, provenance, row order,
and every non-path value are protected by a normalized-record digest. Text logs
received the same exact prefix substitution; original bytes and hashes are
recorded, but the original raw bytes are intentionally unavailable here.

Run the transformation verifier to check public hashes, row counts, allowlisted
pointer use, protected-record digests, builder hash, and the aggregate manifest
digest. See [PRIVACY_REVIEW.md](release/PRIVACY_REVIEW.md) for the threat model.

## Running new GPU measurements

Acquisition scripts are retained for reproducibility, but they are not invoked
by CI and will download/build external artifacts when used without dry-run.
Paths are configurable through `configs/models.yaml` and use
`/home/benchmark-user` as a documented placeholder. Read
[SETUP.md](SETUP.md) first; pin the recorded model revision, hashes, engine tag,
engine commit, CUDA architecture, and experiment YAML. Do not mix newly produced
rows into the three canonical files without creating a new evidence version.

Vision/mmproj is intentionally out of scope (`--no-mmproj`). Model GGUFs,
llama.cpp source/binaries, credentials, `.env` files, and caches are excluded.

## Licensing and third parties

Read [LICENSE_SCOPE.md](LICENSE_SCOPE.md) before reuse. In short: project code,
tests, and configs are MIT; authored documents, prompts, aggregates, reports,
and figures are CC BY 4.0; raw model outputs have a narrower public-research
evidence notice except for the separately published 4,576-row legacy dataset.
Qwen/GGUF and llama.cpp are external dependencies and are not included. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

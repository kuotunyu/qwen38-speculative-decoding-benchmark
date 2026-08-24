# Third-party notices

This repository records versions, hashes, and acquisition instructions for
external software and model artifacts. It does not include their weights,
source trees, or binaries.

## Qwen3.8-27B and GGUF conversion

- Upstream model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- Upstream license: [Apache License 2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)
- Quantized artifact reference:
  [bartowski/Qwen3.8-27B-GGUF revision `f0eec4a4…`](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/tree/f0eec4a4bb4975114a030d048952d83c0a53c034)
- Measured file: `Qwen3.8-27B-Q4_K_M.gguf`, SHA-256
  `e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b`

The upstream/model-card metadata identifies Apache-2.0. No model weight or
GGUF is committed here. Model output rights are addressed separately in
[LICENSE_SCOPE.md](LICENSE_SCOPE.md).

## Qwen3 bridge models

The Qwen3-8B, Qwen3-14B, and Qwen3-0.6B GGUF artifacts referenced by the bridge
benchmark are external Qwen artifacts. Their repository identifiers, measured
file sizes, and SHA-256 values are recorded in
`docs/qwen38-runtime-manifest.json`; no weights are included.

## llama.cpp

- Project: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- License: [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)
- Measured release/tag: `b10588`
- Measured commit: `70adb1b4cea5ee39f867792c78dc59320921eda7`

Neither the llama.cpp source tree nor the measured binary is included. The MIT
license governing llama.cpp does not turn this entire repository into an MIT
work.

## Python dependencies

Resolved Python packages are named and pinned by `uv.lock`; package source and
wheels are not vendored. Each installed package remains under its own metadata
and upstream license. The lockfile is an installation record, not a sublicense
of dependency code.

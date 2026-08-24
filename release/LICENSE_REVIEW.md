# License review

## Verdict

`PASS` for the path-scoped licensing design. The repository does not claim a
blanket MIT license.

## Scope decisions

| Material | Rule |
|---|---|
| Code, scripts, tests, configs, CI, lock/config files | MIT (`SPDX-License-Identifier: MIT`) |
| Authored docs, prompts, aggregates, reports, figures, release narratives | CC BY 4.0 (`SPDX-License-Identifier: CC-BY-4.0`) |
| Legacy `results/raw/tier_*.jsonl` (4,576 rows) | Existing CC BY 4.0 dataset scope retained |
| Qwen Method-v2 raw and legacy smoke outputs | Public research evidence notice; no extra blanket license |
| Qwen/GGUF weights | External Apache-2.0 references; artifacts absent |
| llama.cpp | External MIT project; source and binary absent |

Full license texts are stored in `LICENSES/MIT.txt` and
`LICENSES/CC-BY-4.0.txt`. `LICENSE_SCOPE.md` is linked in the README opening and
controls directory/file interpretation. `THIRD_PARTY_NOTICES.md` separates
upstream licenses from project grants.

## Checks

- No root `LICENSE` file suggests an incorrect repository-wide default.
- README does not state or imply that the whole repository is MIT.
- Model weights and llama.cpp binaries are not distributed.
- The historical 4,576-row CC BY 4.0 dataset scope is not extended to Qwen3.8.
- Raw-output reuse remains subject to upstream/input/third-party rights.

This is a publication-scope review, not legal advice.

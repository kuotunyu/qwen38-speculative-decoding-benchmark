# Privacy and publication-boundary review

## Verdict

`PASS` for the sanitized fresh-history candidate, contingent on the repeatable
release checks in `PUBLICATION_CHECKLIST.md` remaining green at the final Git
tree.

## Source boundary

- Immutable source commit: `5847ba95d93773e125c68554e3b5fa5d163d6b4a`
- Immutable source tree: `fff44b2bcf257f2a055a4625c3499f5e4c13a692`
- The source worktree, original Git history, `.git`, internal plans,
  publication helpers, environments, caches, and credentials are not copied.
- Original canonical raw bytes are intentionally absent. Their byte counts and
  SHA-256 values are provenance metadata only and cannot be recomputed from the
  public repository.

## Deterministic sanitization

Qwen3.8 JSONL is decoded and parsed one row at a time. A single local-home
prefix is replaced by `/home/benchmark-user` only at:

- `launch.argv` string elements
- `launch.binary_path`
- `launch.model_path`
- `server_props.model_alias`
- `server_props.model_path`

Any occurrence in another JSON pointer fails closed. Records are serialized as
compact UTF-8 JSON Lines with LF and a final LF. Non-path values, arrays, object
content, row order, `run_id`, results, timings, speculation counters, and
provenance are covered by a normalized protected-record digest. Other tracked
UTF-8 text uses exact prefix substitution and LF normalization; binary files
must not contain the private token.

## Excluded material

- `.env.example`, `.env`, credentials, tokens, private keys
- `.git`, `.venv`, caches, worktrees
- `PLAN.md`, `INTERVIEW_PREP.md`, `docs/superpowers/**`
- `hf_publish_fix/**` and `scripts/upload_hf.py`
- GGUF, safetensors, llama.cpp source/binaries, and any file over 25 MiB

## Automated review

`scripts/verify_publication.py` scans every tracked/public file for the private
source token, Windows user-profile paths, unexpected Unix home paths, common
credential signatures, `.env`, model-weight extensions, excluded paths, caches,
and oversized artifacts. `scripts/build_publication_copy.py` verifies the
transformation manifest, sanitized raw hashes, protected digests, builder hash,
and complete publication manifest. Adversarial tests cover non-allowlisted
mutation, missing/extra rows, unsanitized tokens, and manifest tampering.

The final local review additionally scans all reachable Git object bytes and
checks that no remote or tag exists. These Git-history checks are intentionally
performed after the fresh commits are created.

## Residual disclosure

The portable placeholder still reveals that the runtime used a Linux-style
home directory, which is necessary to make launch provenance understandable.
Hardware/runtime versions, model hashes, timestamps, prompt/output content, and
failure evidence are intentionally public research provenance, not accidental
personal data.

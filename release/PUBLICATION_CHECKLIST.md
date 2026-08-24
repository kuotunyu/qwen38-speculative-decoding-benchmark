# Publication checklist

Finalized on 2026-08-24 after the fresh Git history and all local release
commands were verified. Remote CI remains intentionally unrun because this
candidate has not been published.

- [x] Destination is an independent repository with clean worktree.
- [x] Canonical source still equals the approved SHA and is clean.
- [x] Only `kuotunyu <61350295+kuotunyu@users.noreply.github.com>` appears in commits.
- [x] No remote, tag, GitHub release, Hugging Face upload, or model download occurred.
- [x] Locked analysis+dev installation succeeds from the public tree.
- [x] Full pytest, Ruff, compile/import, transformation, and privacy checks pass.
- [x] Analyzer reports 1,776/1,776 and `completion gate: True`.
- [x] Recomputed Qwen3.8 aggregates are byte-identical.
- [x] Formal and diagnostic JSONL parse row-by-row.
- [x] Private source token is absent from tracked files and reachable Git objects.
- [x] No absolute user-profile paths, credentials, `.env`, weights, caches, or files over 25 MiB.
- [x] License scope, full license texts, and third-party notices pass review.
- [x] Publication and transformation manifest hashes verify.
- [x] Claim matrix includes supported, limited, historical, inferred, and forbidden claims.
- [x] Candidate has no publication side effects and is ready for owner review.

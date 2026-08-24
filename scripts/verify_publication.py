#!/usr/bin/env python3
"""Fail-closed privacy, licensing, evidence, and artifact audit."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_publication_copy as builder  # noqa: E402


MAX_PUBLIC_BYTES = 25 * 1024 * 1024
PRIVATE_HOME = ("/home/" + "tun" + "2404").encode()
PUBLIC_HOME_USER = b"benchmark-user"
FORMAL_RAW = {
    "qwen38_core.jsonl": 576,
    "qwen38_bridge.jsonl": 1152,
    "qwen38_context.jsonl": 48,
}
DIAGNOSTIC_RAW = {
    "qwen38_smoke.jsonl": 6,
    "qwen38_core_attempt-failed-20260823T095700Z.jsonl": 334,
    "qwen38_bridge_attempt-failed-20260823T124408Z.jsonl": 1152,
}
REQUIRED_RELEASE = {
    "release/PUBLICATION_MANIFEST.json",
    "release/TRANSFORMATION_MANIFEST.json",
    "release/CLAIM_MATRIX.json",
    "release/PRIVACY_REVIEW.md",
    "release/LICENSE_REVIEW.md",
    "release/PUBLICATION_CHECKLIST.md",
}
FORBIDDEN_EXACT = {
    ".env",
    ".env.example",
    "PLAN.md",
    "INTERVIEW_PREP.md",
    "scripts/upload_hf.py",
}
FORBIDDEN_PREFIXES = (
    ".git/",
    ".venv/",
    ".pytest_cache/",
    ".ruff_cache/",
    "docs/superpowers/",
    "hf_publish_fix/",
)


class AuditError(RuntimeError):
    """Raised when the public repository violates a release invariant."""


def _tracked_files(repo: Path) -> list[Path]:
    if (repo / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        return [
            repo / item.decode("utf-8")
            for item in result.stdout.split(b"\0")
            if item
        ]
    ignored = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__"}
    return [
        path
        for path in repo.rglob("*")
        if path.is_file()
        and not any(part in ignored for part in path.relative_to(repo).parts)
    ]


def _jsonl_rows(path: Path) -> int:
    rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise AuditError(f"{path}: blank JSONL row {line_number}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{path}: invalid JSON row {line_number}") from exc
            if not isinstance(record, dict):
                raise AuditError(f"{path}: non-object JSON row {line_number}")
            rows += 1
    return rows


def _assert_equal(label: str, observed, expected) -> None:
    if observed != expected:
        raise AuditError(f"{label}: expected {expected!r}, observed {observed!r}")


def _scan_paths_and_bytes(repo: Path, files: Iterable[Path]) -> None:
    credential_patterns = (
        re.compile(rb"gh[pousr]_[A-Za-z0-9_]{20,}"),
        re.compile(rb"hf_[A-Za-z0-9]{20,}"),
        re.compile(rb"AKIA[0-9A-Z]{16}"),
        re.compile(rb"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    )
    windows_profile = re.compile(rb"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"']+")
    unix_home = re.compile(rb"/home/([A-Za-z0-9._-]+)")
    failures: list[str] = []

    for path in files:
        relative = path.relative_to(repo).as_posix()
        if relative in FORBIDDEN_EXACT or relative.startswith(FORBIDDEN_PREFIXES):
            failures.append(f"excluded path tracked: {relative}")
        if path.name == ".env" or path.name.startswith(".env."):
            failures.append(f"environment file tracked: {relative}")
        if path.suffix.lower() in {".gguf", ".safetensors", ".ckpt", ".bin"}:
            failures.append(f"weight/binary artifact tracked: {relative}")
        size = path.stat().st_size
        if size > MAX_PUBLIC_BYTES:
            failures.append(f"file exceeds 25 MiB: {relative} ({size} bytes)")
        content = path.read_bytes()
        if PRIVATE_HOME in content:
            failures.append(f"private source token: {relative}")
        if windows_profile.search(content):
            failures.append(f"absolute Windows user path: {relative}")
        for match in unix_home.finditer(content):
            if match.group(1) != PUBLIC_HOME_USER:
                failures.append(f"unexpected Unix home user: {relative}")
                break
        if any(pattern.search(content) for pattern in credential_patterns):
            failures.append(f"credential signature: {relative}")

    if failures:
        raise AuditError("publication scan failed:\n" + "\n".join(sorted(failures)))


def _verify_licenses(repo: Path) -> None:
    if (repo / "LICENSE").exists():
        raise AuditError("root LICENSE would imply an ambiguous blanket license")
    mit = (repo / "LICENSES/MIT.txt").read_text(encoding="utf-8")
    cc = (repo / "LICENSES/CC-BY-4.0.txt").read_text(encoding="utf-8")
    scope = (repo / "LICENSE_SCOPE.md").read_text(encoding="utf-8")
    notices = (repo / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    required_fragments = {
        "MIT SPDX": "SPDX-License-Identifier: MIT" in mit,
        "MIT grant": "Permission is hereby granted, free of charge" in mit,
        "CC SPDX": "SPDX-License-Identifier: CC-BY-4.0" in cc,
        "CC legal code": "Section 8 – Interpretation" in cc,
        "non-blanket scope": "no blanket" in scope.lower(),
        "legacy 4576": "4,576" in scope,
        "raw boundary": "no additional blanket" in scope,
        "Qwen notice": "Apache-2.0" in notices,
        "llama notice": "llama.cpp" in notices and "MIT" in notices,
    }
    missing = sorted(name for name, present in required_fragments.items() if not present)
    if missing:
        raise AuditError(f"license review fragments missing: {missing}")


def _verify_claim_matrix(repo: Path) -> None:
    matrix = json.loads((repo / "release/CLAIM_MATRIX.json").read_text("utf-8"))
    allowed = {
        "raw-verified",
        "recomputed aggregate",
        "historical legacy",
        "operational inference",
        "limitation",
        "unsupported",
    }
    _assert_equal("claim categories", set(matrix["allowed_categories"]), allowed)
    categories = {claim["category"] for claim in matrix["claims"]}
    _assert_equal("used claim categories", categories, allowed)
    forbidden = [claim for claim in matrix["claims"] if claim["category"] == "unsupported"]
    if not forbidden or any(claim.get("status") != "forbidden" for claim in forbidden):
        raise AuditError("unsupported claims must be explicitly forbidden")


def audit_repository(repo: Path) -> dict[str, object]:
    repo = repo.resolve()
    files = _tracked_files(repo)
    relative_files = {path.relative_to(repo).as_posix() for path in files}
    missing_release = sorted(REQUIRED_RELEASE - relative_files)
    if missing_release:
        raise AuditError(f"required release files missing: {missing_release}")
    _scan_paths_and_bytes(repo, files)

    builder.verify_transformation_manifest(repo)
    builder.verify_publication_manifest(repo)

    raw_root = repo / "results/qwen38/raw"
    formal_rows = 0
    for name, expected in FORMAL_RAW.items():
        observed = _jsonl_rows(raw_root / name)
        _assert_equal(name, observed, expected)
        formal_rows += observed
    diagnostic_rows = 0
    for name, expected in DIAGNOSTIC_RAW.items():
        observed = _jsonl_rows(raw_root / name)
        _assert_equal(name, observed, expected)
        diagnostic_rows += observed

    legacy_tier_rows = sum(
        _jsonl_rows(path) for path in (repo / "results/raw").glob("tier_*.jsonl")
    )
    _assert_equal("legacy Tier A-F row count", legacy_tier_rows, 4576)

    canonical = json.loads(
        (repo / "configs/qwen38_canonical_sources.json").read_text("utf-8")
    )
    if canonical.get("publication_evidence", {}).get("evidence_class") != (
        "sanitized_publication_copy"
    ):
        raise AuditError("canonical manifest lacks sanitized evidence class")
    if any(
        entry.get("evidence_class") != "sanitized_publication_copy"
        or "original_canonical" not in entry
        for entry in canonical["sources"].values()
    ):
        raise AuditError("canonical source entry lacks public/original boundary")

    gate = json.loads(
        (repo / "results/qwen38/aggregated/completion_gate.json").read_text("utf-8")
    )
    _assert_equal("completion gate", gate.get("passed"), True)
    _assert_equal("completion request count", gate.get("raw_record_count"), 1776)

    readme_head = "\n".join(
        (repo / "README.md").read_text("utf-8").splitlines()[:45]
    )
    for required in (
        "LICENSE_SCOPE.md",
        "RTX 4090",
        "1,776/1,776",
        "2.727",
        "2.709",
        "1.447",
        "1.721",
    ):
        if required not in readme_head:
            raise AuditError(f"README first screen missing: {required}")

    _verify_licenses(repo)
    _verify_claim_matrix(repo)
    return {
        "verdict": "PASS",
        "files_scanned": len(files),
        "formal_rows": formal_rows,
        "diagnostic_rows": diagnostic_rows,
        "legacy_tier_rows": legacy_tier_rows,
        "completion_gate": True,
        "transformation_manifest": "PASS",
        "publication_manifest": "PASS",
        "privacy_scan": "PASS",
        "license_review": "PASS",
        "claim_matrix": "PASS",
    }


def main() -> int:
    report = audit_repository(ROOT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

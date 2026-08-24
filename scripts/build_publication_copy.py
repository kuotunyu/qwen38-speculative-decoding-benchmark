#!/usr/bin/env python3
"""Build and verify the sanitized Qwen3.8 public-candidate evidence copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


SOURCE_PREFIX = "/home/" + "tun" + "2404"
PUBLIC_PREFIX = "/home/benchmark-user"
PATH_SENTINEL = "<LOCAL_HOME>"
TRANSFORMATION_SCHEMA_VERSION = 1
PUBLICATION_SCHEMA_VERSION = 1
BUILDER_VERSION = "1.0.0"

EXCLUDED_EXACT = {
    ".env.example",
    "INTERVIEW_PREP.md",
    "PLAN.md",
    "README.md",
    "scripts/upload_hf.py",
    "tests/test_public_boundary.py",
}
EXCLUDED_PREFIXES = ("docs/superpowers/", "hf_publish_fix/")

PUBLIC_GITATTRIBUTES = """# Portable public-candidate checkout bytes.
* text=auto eol=lf
*.png binary
*.jpg binary
*.jpeg binary
*.gif binary
*.pdf binary
"""


class PublicationError(RuntimeError):
    """Raised when a publication invariant is violated."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pointer_label(path: tuple[str | int, ...]) -> str:
    if len(path) == 3 and path[:2] == ("launch", "argv"):
        return "/launch/argv/*"
    return "/" + "/".join(str(part) for part in path)


def _path_is_allowlisted(path: tuple[str | int, ...]) -> bool:
    if len(path) == 3 and path[:2] == ("launch", "argv"):
        return isinstance(path[2], int)
    return path in {
        ("launch", "binary_path"),
        ("launch", "model_path"),
        ("server_props", "model_alias"),
        ("server_props", "model_path"),
    }


def _walk_strings(value: Any, path: tuple[str | int, ...] = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_strings(child, path + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_strings(child, path + (index,))
    elif isinstance(value, str):
        yield path, value


def _replace_at_path(record: Any, path: tuple[str | int, ...], value: str) -> None:
    target = record
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value


def _normalized_for_protected_digest(record: Any, *, public: bool) -> Any:
    encoded = json.loads(json.dumps(record, ensure_ascii=False))
    expected = PUBLIC_PREFIX if public else SOURCE_PREFIX
    forbidden = SOURCE_PREFIX if public else PUBLIC_PREFIX
    for path, value in list(_walk_strings(encoded)):
        if forbidden in value:
            raise PublicationError(
                f"unexpected path token at {_pointer_label(path)}"
            )
        if expected not in value:
            continue
        if not _path_is_allowlisted(path) or not value.startswith(expected):
            raise PublicationError(
                f"path token in non-allowlisted field {_pointer_label(path)}"
            )
        _replace_at_path(encoded, path, PATH_SENTINEL + value[len(expected) :])
    return encoded


def _protected_digest(records: list[Any], *, public: bool) -> str:
    payload = b"".join(
        json.dumps(
            _normalized_for_protected_digest(record, public=public),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for record in records
    )
    return sha256_bytes(payload)


def _parse_jsonl(data: bytes, path: str) -> list[Any]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PublicationError(f"{path}: JSONL is not UTF-8") from exc
    records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise PublicationError(f"{path}:{line_number}: blank JSONL row")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PublicationError(f"{path}:{line_number}: invalid JSON") from exc
        if not isinstance(record, dict):
            raise PublicationError(f"{path}:{line_number}: row is not an object")
        records.append(record)
    if not records:
        raise PublicationError(f"{path}: JSONL contains no rows")
    return records


def sanitize_jsonl_bytes(data: bytes, path: str) -> tuple[bytes, dict[str, Any]]:
    records = _parse_jsonl(data, path)
    protected_source = _protected_digest(records, public=False)
    changed: Counter[str] = Counter()

    for row_number, record in enumerate(records, start=1):
        for pointer, value in list(_walk_strings(record)):
            if SOURCE_PREFIX not in value:
                continue
            if not _path_is_allowlisted(pointer) or not value.startswith(SOURCE_PREFIX):
                raise PublicationError(
                    f"{path}:{row_number}: source token in non-allowlisted field "
                    f"{_pointer_label(pointer)}"
                )
            _replace_at_path(
                record,
                pointer,
                PUBLIC_PREFIX + value[len(SOURCE_PREFIX) :],
            )
            changed[_pointer_label(pointer)] += 1

    public_bytes = b"".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        + b"\n"
        for record in records
    )
    if SOURCE_PREFIX.encode() in public_bytes:
        raise PublicationError(f"{path}: source path token remains after sanitization")
    protected_public = _protected_digest(records, public=True)
    if protected_source != protected_public:
        raise PublicationError(f"{path}: protected-record digest changed")

    metadata = {
        "row_count": len(records),
        "changed_json_pointers": dict(sorted(changed.items())),
        "protected_records_sha256": protected_source,
        "protected_fields_verdict": "PASS",
        "serialization": "UTF-8 JSON Lines; compact separators; LF; final LF",
    }
    return public_bytes, metadata


def raw_manifest_entry(
    *,
    source_bytes: bytes,
    public_bytes: bytes,
    metadata: dict[str, Any],
    rule: str,
) -> dict[str, Any]:
    return {
        "kind": "jsonl_evidence",
        "rule": rule,
        "original": {
            "bytes": len(source_bytes),
            "sha256": sha256_bytes(source_bytes),
        },
        "public": {
            "bytes": len(public_bytes),
            "sha256": sha256_bytes(public_bytes),
        },
        **metadata,
    }


def verify_public_jsonl(data: bytes, entry: dict[str, Any], path: str) -> None:
    if SOURCE_PREFIX.encode() in data:
        raise PublicationError(f"{path}: source path token remains")
    expected_public = entry.get("public", {})
    if len(data) != expected_public.get("bytes"):
        raise PublicationError(f"{path}: public byte count mismatch")
    if sha256_bytes(data) != expected_public.get("sha256"):
        raise PublicationError(f"{path}: public SHA-256 mismatch")
    records = _parse_jsonl(data, path)
    if len(records) != entry.get("row_count"):
        raise PublicationError(f"{path}: row count mismatch")
    observed_digest = _protected_digest(records, public=True)
    if observed_digest != entry.get("protected_records_sha256"):
        raise PublicationError(f"{path}: protected-record digest mismatch")


def _manifest_payload(manifest: dict[str, Any]) -> bytes:
    unsigned = dict(manifest)
    unsigned.pop("aggregate_manifest_digest", None)
    return json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def manifest_digest(manifest: dict[str, Any]) -> str:
    return sha256_bytes(_manifest_payload(manifest))


def verify_transformation_manifest(repo: Path) -> None:
    manifest_path = repo / "release" / "TRANSFORMATION_MANIFEST.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicationError("cannot read transformation manifest") from exc
    expected_digest = manifest.get("aggregate_manifest_digest")
    if expected_digest != manifest_digest(manifest):
        raise PublicationError("aggregate manifest digest mismatch")
    if manifest.get("schema_version") != TRANSFORMATION_SCHEMA_VERSION:
        raise PublicationError("unsupported transformation manifest schema")
    builder_path = repo / "scripts" / "build_publication_copy.py"
    if builder_path.is_file():
        observed_builder_sha = sha256_bytes(builder_path.read_bytes())
        if observed_builder_sha != manifest.get("builder_sha256"):
            raise PublicationError("publication builder SHA-256 mismatch")
    for relative, entry in manifest.get("files", {}).items():
        path = repo / relative
        if not path.is_file():
            raise PublicationError(f"{relative}: public file missing")
        data = path.read_bytes()
        if entry.get("kind") == "jsonl_evidence":
            verify_public_jsonl(data, entry, relative)
            continue
        expected = entry.get("public", {})
        if len(data) != expected.get("bytes"):
            raise PublicationError(f"{relative}: public byte count mismatch")
        if sha256_bytes(data) != expected.get("sha256"):
            raise PublicationError(f"{relative}: public SHA-256 mismatch")
        if SOURCE_PREFIX.encode() in data:
            raise PublicationError(f"{relative}: source path token remains")


def _git(source: Path, *arguments: str, binary: bool = False):
    result = subprocess.run(
        ["git", *arguments],
        cwd=source,
        check=False,
        capture_output=True,
        text=not binary,
    )
    if result.returncode != 0:
        error = result.stderr if not binary else result.stderr.decode(errors="replace")
        raise PublicationError(f"git {' '.join(arguments)} failed: {error.strip()}")
    return result.stdout


def _source_identity(source: Path, expected_source_sha: str) -> tuple[str, str]:
    if not source.is_dir():
        raise PublicationError("canonical source directory does not exist")
    observed_sha = _git(source, "rev-parse", "HEAD").strip()
    if observed_sha != expected_source_sha:
        raise PublicationError(
            f"source SHA mismatch: expected {expected_source_sha}, observed {observed_sha}"
        )
    status = _git(source, "status", "--porcelain")
    if status:
        raise PublicationError("source worktree is not clean")
    source_tree = _git(source, "rev-parse", "HEAD^{tree}").strip()
    return observed_sha, source_tree


def _tracked_paths(source: Path) -> list[str]:
    output = _git(source, "ls-tree", "-r", "-z", "--name-only", "HEAD", binary=True)
    return sorted(
        item.decode("utf-8") for item in output.split(b"\0") if item
    )


def _excluded(relative: str) -> bool:
    return relative in EXCLUDED_EXACT or relative.startswith(EXCLUDED_PREFIXES)


def _normalize_text_bytes(data: bytes) -> tuple[bytes, bool]:
    if b"\0" in data:
        return data, False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data, False
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.encode("utf-8"), True


def _ordinary_manifest_entry(
    original: bytes,
    public: bytes,
    *,
    kind: str,
    rule: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "rule": rule,
        "original": {"bytes": len(original), "sha256": sha256_bytes(original)},
        "public": {"bytes": len(public), "sha256": sha256_bytes(public)},
        "protected_fields_verdict": "PASS",
    }


def _adapt_canonical_sources(
    original: bytes,
    transformed_raw: dict[str, tuple[bytes, dict[str, Any]]],
    *,
    source_sha: str,
    source_tree: str,
) -> bytes:
    try:
        document = json.loads(original)
    except json.JSONDecodeError as exc:
        raise PublicationError("canonical source manifest is invalid JSON") from exc
    for name, entry in document.get("sources", {}).items():
        relative = entry.get("path")
        if relative not in transformed_raw:
            raise PublicationError(f"canonical source {name} does not map to public raw")
        public_bytes, _ = transformed_raw[relative]
        original_metadata = {
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
            "availability_note": (
                "Original canonical bytes remain outside this public repository; "
                "the original hash is provenance metadata, not publicly recomputable."
            ),
        }
        entry["bytes"] = len(public_bytes)
        entry["sha256"] = sha256_bytes(public_bytes)
        entry["evidence_class"] = "sanitized_publication_copy"
        entry["original_canonical"] = original_metadata
    document["publication_evidence"] = {
        "evidence_class": "sanitized_publication_copy",
        "source_git_sha": source_sha,
        "source_git_tree": source_tree,
        "path_substitution_rule": "local_home_prefix_v1",
    }
    return (
        json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )


def _prepared_export(
    source: Path,
    *,
    source_sha: str,
    source_tree: str,
) -> dict[str, tuple[bytes, bytes, dict[str, Any]]]:
    originals: dict[str, bytes] = {}
    for relative in _tracked_paths(source):
        if not _excluded(relative):
            originals[relative] = (source / relative).read_bytes()

    prepared: dict[str, tuple[bytes, bytes, dict[str, Any]]] = {}
    transformed_raw: dict[str, tuple[bytes, dict[str, Any]]] = {}
    canonical_path = "configs/qwen38_canonical_sources.json"

    for relative, original in originals.items():
        if relative == canonical_path:
            continue
        if relative.startswith("results/qwen38/raw/") and relative.endswith(".jsonl"):
            public, metadata = sanitize_jsonl_bytes(original, relative)
            entry = raw_manifest_entry(
                source_bytes=original,
                public_bytes=public,
                metadata=metadata,
                rule="raw_jsonl_allowlisted_path_substitution_v1",
            )
            transformed_raw[relative] = (public, metadata)
            prepared[relative] = (original, public, entry)
            continue
        if relative == ".gitattributes":
            public = PUBLIC_GITATTRIBUTES.encode("utf-8")
            entry = _ordinary_manifest_entry(
                original,
                public,
                kind="text",
                rule="portable_lf_gitattributes_policy_v1",
            )
            prepared[relative] = (original, public, entry)
            continue
        normalized, is_text = _normalize_text_bytes(original)
        if is_text:
            had_source_prefix = SOURCE_PREFIX.encode() in normalized
            public = normalized.replace(
                SOURCE_PREFIX.encode(), PUBLIC_PREFIX.encode()
            )
            if had_source_prefix:
                rule = "exact_local_home_prefix_substitution_v1"
            elif public != original:
                rule = "utf8_lf_normalization_v1"
            else:
                rule = "identity_v1"
            kind = "text"
        else:
            if SOURCE_PREFIX.encode() in original:
                raise PublicationError(f"{relative}: source path token in binary file")
            public = original
            rule = "identity_v1"
            kind = "binary"
        prepared[relative] = (
            original,
            public,
            _ordinary_manifest_entry(original, public, kind=kind, rule=rule),
        )

    if canonical_path in originals:
        original = originals[canonical_path]
        public = _adapt_canonical_sources(
            original,
            transformed_raw,
            source_sha=source_sha,
            source_tree=source_tree,
        )
        prepared[canonical_path] = (
            original,
            public,
            _ordinary_manifest_entry(
                original,
                public,
                kind="publication_canonical_manifest",
                rule="sanitized_canonical_source_manifest_v1",
            ),
        )

    if ".gitattributes" not in prepared:
        # Generated public-only files are represented by PUBLICATION_MANIFEST, not
        # as transformations of nonexistent canonical files.
        pass
    return prepared


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )


def _transformation_manifest(
    entries: dict[str, dict[str, Any]],
    *,
    source_sha: str,
    source_tree: str,
    generated_at: str,
    builder_sha256: str,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": TRANSFORMATION_SCHEMA_VERSION,
        "rules_version": "qwen38-publication-sanitizer-v1",
        "builder_version": BUILDER_VERSION,
        "builder_sha256": builder_sha256,
        "generated_at": generated_at,
        "source": {"git_sha": source_sha, "git_tree": source_tree},
        "source_original_bytes_included": False,
        "files": dict(sorted(entries.items())),
    }
    manifest["aggregate_manifest_digest"] = manifest_digest(manifest)
    return manifest


def build_publication_copy(
    source: Path,
    destination: Path,
    *,
    expected_source_sha: str,
    generated_at: str,
) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise PublicationError(f"destination already exists: {destination}")
    source_sha, source_tree = _source_identity(source, expected_source_sha)
    prepared = _prepared_export(
        source, source_sha=source_sha, source_tree=source_tree
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent)
    )
    try:
        for relative, (_, public, _) in prepared.items():
            output = staging / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(public)
        if ".gitattributes" not in prepared:
            (staging / ".gitattributes").write_text(
                PUBLIC_GITATTRIBUTES, encoding="utf-8", newline="\n"
            )
        builder_source = Path(__file__).resolve()
        builder_output = staging / "scripts" / "build_publication_copy.py"
        builder_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(builder_source, builder_output)
        builder_sha = sha256_bytes(builder_source.read_bytes())
        manifest = _transformation_manifest(
            {relative: entry for relative, (_, _, entry) in prepared.items()},
            source_sha=source_sha,
            source_tree=source_tree,
            generated_at=generated_at,
            builder_sha256=builder_sha,
        )
        _write_json(staging / "release" / "TRANSFORMATION_MANIFEST.json", manifest)
        verify_transformation_manifest(staging)
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _ignored_public_path(relative: Path) -> bool:
    ignored_parts = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__"}
    return any(part in ignored_parts for part in relative.parts)


def _publication_files(repo: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in repo.rglob("*") if item.is_file()):
        relative_path = path.relative_to(repo)
        relative = relative_path.as_posix()
        if _ignored_public_path(relative_path):
            continue
        if relative == "release/PUBLICATION_MANIFEST.json":
            continue
        data = path.read_bytes()
        files[relative] = {"bytes": len(data), "sha256": sha256_bytes(data)}
    return files


def write_publication_manifest(
    repo: Path,
    *,
    source_sha: str,
    source_tree: str,
    generated_at: str,
) -> None:
    repo = repo.resolve()
    files = _publication_files(repo)
    content_digest = sha256_bytes(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    document = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "generated_at": generated_at,
        "source": {"git_sha": source_sha, "git_tree": source_tree},
        "manifest_scope": (
            "Every repository file except .git, caches, virtual environments, "
            "and this self-referential manifest."
        ),
        "files": files,
        "aggregate_content_digest": content_digest,
    }
    document["aggregate_manifest_digest"] = manifest_digest(document)
    _write_json(repo / "release" / "PUBLICATION_MANIFEST.json", document)


def verify_publication_manifest(repo: Path) -> None:
    path = repo / "release" / "PUBLICATION_MANIFEST.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicationError("cannot read publication manifest") from exc
    if manifest.get("aggregate_manifest_digest") != manifest_digest(manifest):
        raise PublicationError("publication aggregate manifest digest mismatch")
    expected_files = manifest.get("files", {})
    observed_files = _publication_files(repo)
    if set(expected_files) != set(observed_files):
        missing = sorted(set(expected_files) - set(observed_files))
        extra = sorted(set(observed_files) - set(expected_files))
        raise PublicationError(
            f"publication file set mismatch; missing={missing}; extra={extra}"
        )
    for relative, expected in expected_files.items():
        observed = observed_files[relative]
        if observed["bytes"] != expected.get("bytes"):
            raise PublicationError(f"{relative}: public byte count mismatch")
        if observed["sha256"] != expected.get("sha256"):
            raise PublicationError(f"{relative}: public SHA-256 mismatch")
    content_digest = sha256_bytes(
        json.dumps(
            expected_files, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    if content_digest != manifest.get("aggregate_content_digest"):
        raise PublicationError("publication aggregate content digest mismatch")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="create a sanitized fresh export")
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--destination", type=Path, required=True)
    build.add_argument("--source-sha", required=True)
    build.add_argument("--generated-at", required=True)

    verify_transform = subparsers.add_parser(
        "verify-transformation", help="verify public transformed evidence"
    )
    verify_transform.add_argument("--repo", type=Path, default=Path("."))

    write_publication = subparsers.add_parser(
        "write-publication-manifest", help="write the complete public file manifest"
    )
    write_publication.add_argument("--repo", type=Path, default=Path("."))
    write_publication.add_argument("--source-sha", required=True)
    write_publication.add_argument("--source-tree", required=True)
    write_publication.add_argument("--generated-at", required=True)

    verify_publication = subparsers.add_parser(
        "verify-publication", help="verify the complete public file manifest"
    )
    verify_publication.add_argument("--repo", type=Path, default=Path("."))
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "build":
        build_publication_copy(
            arguments.source,
            arguments.destination,
            expected_source_sha=arguments.source_sha,
            generated_at=arguments.generated_at,
        )
    elif arguments.command == "verify-transformation":
        verify_transformation_manifest(arguments.repo.resolve())
    elif arguments.command == "write-publication-manifest":
        write_publication_manifest(
            arguments.repo,
            source_sha=arguments.source_sha,
            source_tree=arguments.source_tree,
            generated_at=arguments.generated_at,
        )
    elif arguments.command == "verify-publication":
        verify_publication_manifest(arguments.repo.resolve())
    else:  # pragma: no cover - argparse enforces the choices
        raise PublicationError(f"unsupported command: {arguments.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import build_publication_copy as builder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = PROJECT_ROOT / "scripts" / "verify_publication.py"
SOURCE_PREFIX = "/home/" + "tun" + "2404"
PUBLIC_PREFIX = "/home/benchmark-user"


def _load_verifier():
    assert VERIFIER_PATH.is_file(), "publication verifier has not been implemented"
    spec = importlib.util.spec_from_file_location("publication_verifier", VERIFIER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _record(output="ok"):
    return {
        "run_id": "immutable-run-id",
        "output": output,
        "launch": {
            "argv": [
                f"{SOURCE_PREFIX}/llama.cpp/llama-server",
                "-m",
                f"{SOURCE_PREFIX}/models/model.gguf",
            ],
            "binary_path": f"{SOURCE_PREFIX}/llama.cpp/llama-server",
            "model_path": f"{SOURCE_PREFIX}/models/model.gguf",
        },
        "server_props": {
            "model_alias": f"{SOURCE_PREFIX}/models/model.gguf",
            "model_path": f"{SOURCE_PREFIX}/models/model.gguf",
        },
        "timings": {"predicted_ms": 12.5},
    }


def _jsonl(*records):
    return b"".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
        + b"\r\n"
        for record in records
    )


def _entry(source):
    public, metadata = builder.sanitize_jsonl_bytes(source, "fixture.jsonl")
    entry = builder.raw_manifest_entry(
        source_bytes=source,
        public_bytes=public,
        metadata=metadata,
        rule="raw_jsonl_allowlisted_path_substitution_v1",
    )
    return public, entry


def test_publication_verifier_exists():
    assert VERIFIER_PATH.is_file(), "publication verifier has not been implemented"


def test_publication_verifier_supports_direct_script_execution():
    result = subprocess.run(
        [sys.executable, str(VERIFIER_PATH)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_nonallowlisted_source_path_mutation_fails_closed():
    record = _record(output=f"private pointer: {SOURCE_PREFIX}/notes")
    with pytest.raises(builder.PublicationError, match="non-allowlisted"):
        builder.sanitize_jsonl_bytes(_jsonl(record), "fixture.jsonl")


def test_nonallowlisted_public_value_mutation_fails_protected_digest():
    public, entry = _entry(_jsonl(_record()))
    record = json.loads(public)
    record["timings"]["predicted_ms"] = 99
    mutated = (
        json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
        + b"\n"
    )
    entry["public"] = {
        "bytes": len(mutated),
        "sha256": hashlib.sha256(mutated).hexdigest(),
    }
    with pytest.raises(builder.PublicationError, match="protected-record digest"):
        builder.verify_public_jsonl(mutated, entry, "fixture.jsonl")


@pytest.mark.parametrize("mode", ["missing", "extra"])
def test_missing_or_extra_jsonl_row_fails_closed(mode):
    public, entry = _entry(_jsonl(_record(), _record(output="second")))
    lines = public.splitlines(keepends=True)
    mutated = b"".join(lines[:-1] if mode == "missing" else lines + [lines[-1]])
    entry["public"] = {
        "bytes": len(mutated),
        "sha256": hashlib.sha256(mutated).hexdigest(),
    }
    with pytest.raises(builder.PublicationError, match="row count"):
        builder.verify_public_jsonl(mutated, entry, "fixture.jsonl")


def test_unsanitized_token_fails_closed():
    public, entry = _entry(_jsonl(_record()))
    leaked = public.replace(PUBLIC_PREFIX.encode(), SOURCE_PREFIX.encode())
    entry["public"] = {
        "bytes": len(leaked),
        "sha256": hashlib.sha256(leaked).hexdigest(),
    }
    with pytest.raises(builder.PublicationError, match="source path token"):
        builder.verify_public_jsonl(leaked, entry, "fixture.jsonl")


def test_manifest_hash_mismatch_fails_closed(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    manifest = {
        "schema_version": builder.TRANSFORMATION_SCHEMA_VERSION,
        "files": {},
        "aggregate_manifest_digest": "0" * 64,
    }
    (release / "TRANSFORMATION_MANIFEST.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(builder.PublicationError, match="aggregate manifest digest"):
        builder.verify_transformation_manifest(tmp_path)


def test_repository_publication_contract():
    verifier = _load_verifier()
    report = verifier.audit_repository(PROJECT_ROOT)
    assert report["formal_rows"] == 1776
    assert report["diagnostic_rows"] == 1492
    assert report["legacy_tier_rows"] == 4576
    assert report["verdict"] == "PASS"

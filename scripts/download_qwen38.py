"""Acquire the single pinned Qwen3.8 GGUF into the isolated WSL model directory.

The dry-run mode is deliberately side-effect free so it can be used as an
auditable contract check before a 17.8 GB transfer.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def _configured_distro() -> str:
    config = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    distro = config.get("extension_runtime", {}).get("distro")
    if distro != "Ubuntu-bench":
        raise RuntimeError(
            f"Qwen3.8 acquisition requires pinned WSL distro 'Ubuntu-bench', got {distro!r}"
        )
    return distro


WSL_DISTRO = _configured_distro()
REPOSITORY = "bartowski/Qwen3.8-27B-GGUF"
REVISION = "f0eec4a4bb4975114a030d048952d83c0a53c034"
FILENAME = "Qwen3.8-27B-Q4_K_M.gguf"
MODELS_DIRECTORY = "/home/benchmark-user/models/specdec-qwen38"
DESTINATION = f"{MODELS_DIRECTORY}/{FILENAME}"
EXPECTED_BYTES = 17772537440
EXPECTED_SHA256 = "e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b"
URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FILENAME}"


def existing_part_action(*, exists: bool, actual_bytes: int, actual_sha256: str) -> str:
    """Decide whether a known `.part` is ready to publish or must resume."""
    if exists and actual_bytes == EXPECTED_BYTES and actual_sha256 == EXPECTED_SHA256:
        return "publish"
    return "resume"


def dry_run_payload() -> dict[str, object]:
    return {
        "mode": "dry-run",
        "wsl_distro": WSL_DISTRO,
        "repository": REPOSITORY,
        "revision": REVISION,
        "filename": FILENAME,
        "url": URL,
        "destination": DESTINATION,
        "expected_bytes": EXPECTED_BYTES,
        "sha256": EXPECTED_SHA256,
    }


def download_command() -> str:
    """Return a shell program made solely from fixed, pinned values."""
    return f"""set -euo pipefail
destination='{DESTINATION}'
part="${{destination}}.part"
expected_bytes='{EXPECTED_BYTES}'
expected_sha256='{EXPECTED_SHA256}'
url='{URL}'

verify_file() {{
    local path="$1"
    local actual_bytes actual_sha256
    actual_bytes="$(stat -c '%s' -- "$path")"
    actual_sha256="$(sha256sum -- "$path" | awk '{{print $1}}')"
    [ "$actual_bytes" = "$expected_bytes" ] && [ "$actual_sha256" = "$expected_sha256" ]
}}

publish_part() {{
    if [ -e "$destination" ]; then
        printf '%s\\n' "refusing to overwrite final file created during download: $destination" >&2
        exit 1
    fi
    mv --no-clobber -- "$part" "$destination"
    if [ -e "$part" ]; then
        printf '%s\\n' "refusing to replace final file: $destination" >&2
        exit 1
    fi
    printf '%s\\n' "[ok] verified and atomically published: $destination"
}}

if [ -e "$destination" ]; then
    if verify_file "$destination"; then
        printf '%s\\n' "[skip] verified existing final: $destination"
        exit 0
    fi
    printf '%s\\n' "refusing to overwrite mismatched final file: $destination" >&2
    exit 1
fi

mkdir -p -- "$(dirname -- "$destination")"
if [ -e "$part" ] && verify_file "$part"; then
    publish_part
    exit 0
fi
curl --fail --location --continue-at - --output "$part" "$url"

if ! verify_file "$part"; then
    printf '%s\\n' "downloaded .part failed expected byte count or SHA256: $part" >&2
    exit 1
fi
publish_part
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print the pinned acquisition contract")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps(dry_run_payload(), separators=(",", ":")))
        return

    completed = subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "-e", "bash", "-lc", download_command()]
    )
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()

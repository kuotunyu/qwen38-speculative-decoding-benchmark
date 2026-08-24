from scripts.extension.provenance import run_id_of, sha256_file, sha256_json


def test_sha256_file_hashes_file_bytes(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"qwen3.8\x00")
    assert sha256_file(path) == "de942d0bee5c998a1e8c5bfdf3aa03b05b862e0c51d5d08a187e83c43d7fa463"


def test_run_id_changes_when_engine_or_model_hash_changes():
    base = {
        "experiment": "x",
        "engine_sha256": "a",
        "model_sha256": "m",
        "prompt_id": "p",
        "epoch": 0,
    }
    assert run_id_of(base) != run_id_of({**base, "engine_sha256": "b"})
    assert run_id_of(base) != run_id_of({**base, "model_sha256": "n"})


def test_sha256_json_is_independent_of_mapping_order():
    assert sha256_json({"a": 1, "b": 2}) == sha256_json({"b": 2, "a": 1})

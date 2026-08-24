import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from scripts.analyze_extension import (
    _by_config_task,
    _completion_gate,
    _normalize_ngram_zero_counters,
    _quality_rows,
    _speculation_counter_inventory,
    analyze,
    derive_required_coverage,
    paired_prompt_summary,
)


def six_measurements():
    """Hand-derived prompt medians: p1 = 40/20 = 2; p2 = 15/10 = 1.5."""
    return pd.DataFrame([
        {"task": "code", "prompt_id": "p1", "config_id": "base", "status": "ok",
         "epoch": 0, "predicted_per_second": 10.0, "draft_n": 0, "draft_n_accepted": 0},
        {"task": "code", "prompt_id": "p1", "config_id": "base", "status": "ok",
         "epoch": 1, "predicted_per_second": 30.0, "draft_n": 0, "draft_n_accepted": 0},
        {"task": "code", "prompt_id": "p1", "config_id": "mtp", "status": "ok",
         "epoch": 0, "predicted_per_second": 30.0, "draft_n": 4, "draft_n_accepted": 3},
        {"task": "code", "prompt_id": "p1", "config_id": "mtp", "status": "ok",
         "epoch": 1, "predicted_per_second": 50.0, "draft_n": 10, "draft_n_accepted": 5},
        {"task": "code", "prompt_id": "p2", "config_id": "base", "status": "ok",
         "epoch": 0, "predicted_per_second": 10.0, "draft_n": 0, "draft_n_accepted": 0},
        {"task": "code", "prompt_id": "p2", "config_id": "mtp", "status": "ok",
         "epoch": 0, "predicted_per_second": 15.0, "draft_n": 2, "draft_n_accepted": 1},
    ])


def test_paired_summary_uses_per_prompt_epoch_medians_and_pooled_acceptance():
    summary = paired_prompt_summary(six_measurements(), "base", "mtp")

    row = summary.iloc[0]
    assert row["task"] == "code"
    assert row["n_prompts"] == 2
    assert row["speedup_median"] == pytest.approx(1.75)
    # The ratio of global medians is 30 / 10 = 3; it must not be used.
    assert row["speedup_median"] != pytest.approx(3.0)
    # Candidate totals are accepted=3+5+1 and drafted=4+10+2.
    assert row["acceptance_pooled"] == pytest.approx(9 / 16)


def test_paired_summary_bootstrap_ci_is_deterministic_and_has_10000_resamples():
    first = paired_prompt_summary(six_measurements(), "base", "mtp", bootstrap_seed=7)
    second = paired_prompt_summary(six_measurements(), "base", "mtp", bootstrap_seed=7)

    assert first.loc[0, "bootstrap_resamples"] == 10_000
    assert first.loc[0, "speedup_ci_low"] == second.loc[0, "speedup_ci_low"]
    assert first.loc[0, "speedup_ci_high"] == second.loc[0, "speedup_ci_high"]
    assert first.loc[0, "speedup_ci_low"] <= 1.75 <= first.loc[0, "speedup_ci_high"]


def write_required_coverage_fixture(root):
    """A small frozen-plan analogue: three formal experiments, no smoke."""
    (root / "configs" / "experiments").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "prompts").mkdir()
    (root / "prompts" / "code.jsonl").write_text(
        '{"id": "code-py", "user": "```python\\ndef answer(): pass\\n```"}\n'
        '{"id": "code-js", "user": "```javascript\\nfunction answer() {}\\n```"}\n',
        encoding="utf-8",
    )
    (root / "prompts" / "json.jsonl").write_text(
        '{"id": "json-1", "user": "return JSON"}\n', encoding="utf-8"
    )
    (root / "configs" / "tasks.yaml").write_text(yaml.safe_dump({"tasks": {
        "code": {"prompts_file": "prompts/code.jsonl"},
        "json_extract": {"prompts_file": "prompts/json.jsonl"},
    }}), encoding="utf-8")
    model_hashes = {
        "qwen38_core": "1" * 64,
        "qwen38_bridge": "2" * 64,
        "qwen38_context": "3" * 64,
    }
    for name in ("qwen38_core", "qwen38_bridge", "qwen38_context"):
        experiment = {
            "name": name, "method_version": 2,
            "tasks": ["code", "json_extract"], "epochs": 1,
            "configs": [
                {"id": f"{name}-base", "model": name, "sampling": "t0", "spec_type": "none"},
                {"id": f"{name}-mtp", "model": name, "sampling": "t0", "spec_type": "draft-mtp"},
            ],
        }
        (root / "configs" / "experiments" / f"{name}.yaml").write_text(
            yaml.safe_dump(experiment), encoding="utf-8"
        )
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "models": {
            name: {"sha256": digest} for name, digest in model_hashes.items()
        }
    }), encoding="utf-8")
    (root / "docs" / "qwen38-runtime-manifest.json").write_text(json.dumps({
        "engine_commit": "e" * 40,
        "binary_sha256": "f" * 64,
        "models": {
            name: {"sha256": digest} for name, digest in model_hashes.items()
        },
    }), encoding="utf-8")
    return derive_required_coverage(root)


def records_and_quality_for(coverage):
    records, quality = [], []
    methods = {
        (row["experiment"], row["config_id"]): row["spec_type"]
        for row in coverage["config_methods"].to_dict("records")
    }
    for cell in coverage["request_cells"].to_dict("records"):
        spec_type = methods[(cell["experiment"], cell["config_id"])]
        record = {**{key: cell[key] for key in ("experiment", "config_id", "task", "prompt_id", "epoch")},
                  "status": "ok", "predicted_per_second": 10.0,
                  "draft_n": 1 if spec_type != "none" else None,
                  "draft_n_accepted": 1 if spec_type != "none" else None}
        records.append(record)
        quality.append({
            **{key: cell[key] for key in ("experiment", "config_id", "task", "prompt_id", "epoch")},
            "nonempty": True,
            "json_valid": True if cell["task"] == "json_extract" else None,
            "json_direct_valid": True if cell["task"] == "json_extract" else None,
            "json_fenced_valid": False if cell["task"] == "json_extract" else None,
            "code_syntax_valid": True if cell["python_syntax_required"] else None,
        })
    return pd.DataFrame(records), pd.DataFrame(quality)


def test_completion_gate_blocks_ok_rows_without_usable_throughput_or_pair(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    first = coverage["request_cells"].iloc[0]
    records = pd.DataFrame([{
        "experiment": first["experiment"], "config_id": first["config_id"],
        "task": first["task"], "prompt_id": first["prompt_id"], "epoch": first["epoch"],
        "status": "ok", "predicted_per_second": None,
    }])
    quality = pd.DataFrame([{
        "experiment": first["experiment"], "config_id": first["config_id"],
        "task": first["task"], "prompt_id": first["prompt_id"], "epoch": first["epoch"],
        "nonempty": True, "json_valid": None, "code_syntax_valid": None,
    }])

    gate = _completion_gate(records, quality, coverage)

    assert gate["passed"] is False
    assert "missing_or_nonpositive_successful_request_cells" in gate["failing_conditions"]
    assert "missing_required_paired_comparisons" in gate["failing_conditions"]


def test_completion_gate_blocks_missing_json_and_unverified_required_python(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    records, quality = records_and_quality_for(coverage)
    quality = quality[quality["task"] != "json_extract"].copy()
    quality.loc[quality["task"] == "code", "code_syntax_valid"] = None

    gate = _completion_gate(records, quality, coverage)

    assert gate["passed"] is False
    assert "missing_required_json_extract_quality_rows" in gate["failing_conditions"]
    assert "unverified_required_python_syntax_rows" in gate["failing_conditions"]


def test_completion_gate_passes_complete_minimal_derived_coverage(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    records, quality = records_and_quality_for(coverage)

    gate = _completion_gate(records, quality, coverage)

    assert gate["expected_request_count"] == 18
    assert gate["observed_usable_success_count"] == 18
    assert gate["expected_json_extract_count"] == 6
    assert gate["observed_valid_json_count"] == 6
    assert gate["observed_direct_valid_json_count"] == 6
    assert gate["observed_fenced_valid_json_count"] == 0
    assert gate["expected_python_code_count"] == 6
    assert gate["observed_python_syntax_valid_count"] == 6
    assert gate["expected_javascript_code_count"] == 6
    assert gate["javascript_code_unverified_count"] == 6
    assert gate["failing_conditions"] == []
    assert gate["passed"] is True


RUNNER_COMMITS = {
    "qwen38_core": "a" * 40,
    "qwen38_bridge": "b" * 40,
    "qwen38_context": "c" * 40,
}


def _test_sha_json(value):
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _seal_fixture_records(root, records):
    tasks = yaml.safe_load((root / "configs" / "tasks.yaml").read_text(encoding="utf-8"))
    runtime = json.loads((root / "docs" / "qwen38-runtime-manifest.json").read_text())
    experiments = {
        name: yaml.safe_load(
            (root / "configs" / "experiments" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        for name in RUNNER_COMMITS
    }
    prompt_maps = {}
    for task, definition in tasks["tasks"].items():
        prompt_maps[task] = {
            prompt["id"]: prompt for prompt in (
                json.loads(line) for line in
                (root / definition["prompts_file"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
    sealed = []
    for original in records:
        record = dict(original)
        experiment = experiments[record["experiment"]]
        config = next(item for item in experiment["configs"] if item["id"] == record["config_id"])
        prompt = prompt_maps[record["task"]][record["prompt_id"]]
        model = config["model"]
        draft = config.get("draft_model")
        identity = {
            "experiment": record["experiment"], "method_version": 2,
            "config_id": record["config_id"], "task": record["task"],
            "prompt_id": record["prompt_id"], "epoch": record["epoch"],
            "engine_commit": runtime["engine_commit"],
            "engine_sha256": runtime["binary_sha256"],
            "model_sha256": runtime["models"][model]["sha256"],
            "draft_model_sha256": runtime["models"][draft]["sha256"] if draft else None,
            "config_sha256": _test_sha_json(config),
            "prompt_sha256": _test_sha_json(prompt),
            "runner_commit": RUNNER_COMMITS[record["experiment"]],
        }
        record.update(identity)
        record["model"] = model
        record["draft_model"] = draft
        record["spec_type"] = config.get("spec_type", "none")
        record["content_sha256"] = hashlib.sha256(
            record.get("content", "").encode("utf-8")
        ).hexdigest()
        record["run_id"] = _test_sha_json(identity)
        sealed.append(record)
    return sealed


def _refresh_source_manifest(root, experiment):
    manifest_path = root / "configs" / "qwen38_canonical_sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["sources"][experiment]
    path = root / source["path"]
    source["bytes"] = path.stat().st_size
    source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def write_raw_input_fixture(root, records, diagnostic_failures=6):
    raw_dir = root / "raw"
    raw_dir.mkdir()
    records = _seal_fixture_records(root, records)
    for experiment in ("qwen38_core", "qwen38_bridge", "qwen38_context"):
        formal_records = [record for record in records if record["experiment"] == experiment]
        (raw_dir / f"{experiment}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in formal_records),
            encoding="utf-8",
        )
    (raw_dir / "qwen38_smoke.jsonl").write_text(
        json.dumps({"status": "error", "error": "diagnostic smoke"}) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "qwen38_core_attempt-failed-example.jsonl").write_text(
        "".join(
            json.dumps({"status": "error", "error": f"diagnostic {index}"}) + "\n"
            for index in range(diagnostic_failures - 1)
        ),
        encoding="utf-8",
    )
    sources = {}
    for experiment in RUNNER_COMMITS:
        path = raw_dir / f"{experiment}.jsonl"
        sources[experiment] = {
            "experiment": experiment,
            "filename": path.name,
            "path": f"raw/{path.name}",
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "runner_commit": RUNNER_COMMITS[experiment],
        }
    (root / "configs" / "qwen38_canonical_sources.json").write_text(
        json.dumps({"schema_version": 1, "sources": sources}), encoding="utf-8"
    )
    return raw_dir


def complete_formal_records(coverage):
    records, _ = records_and_quality_for(coverage)
    result = records.to_dict("records")
    for record in result:
        record["run_id"] = "-".join(str(record[key]) for key in (
            "experiment", "config_id", "task", "prompt_id", "epoch"
        ))
        record["content"] = (
            "{}" if record["task"] == "json_extract"
            else "def answer():\n    pass" if record["prompt_id"] == "code-py"
            else "function answer() {}"
        )
    return result


@pytest.mark.filterwarnings("error:The behavior of DataFrame concatenation")
def test_analysis_uses_only_named_formal_files_and_inventories_diagnostics(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    out_dir = tmp_path / "aggregated"

    gate = analyze(raw_dir, out_dir, tmp_path)

    assert gate["passed"] is True
    assert gate["raw_record_count"] == 18
    assert gate["failure_record_count"] == 0
    assert gate["input_inventory"] == {
        "formal_source_files": [
            "qwen38_core.jsonl", "qwen38_bridge.jsonl", "qwen38_context.jsonl"
        ],
        "canonical_source_manifest": "configs/qwen38_canonical_sources.json",
        "canonical_sources_verified": True,
        "excluded_diagnostic_source_files": [
            "qwen38_core_attempt-failed-example.jsonl", "qwen38_smoke.jsonl"
        ],
            "diagnostic_record_count": 6,
            "diagnostic_failure_count": 6,
            "normalized_ngram_zero_counter_record_count": 0,
        }
    assert pd.read_csv(out_dir / "failures.csv").empty
    paired = pd.read_csv(out_dir / "paired_speedups.csv")
    assert set(
        paired[["experiment", "baseline_id", "candidate_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ) == set(
        coverage["required_comparisons"]
        [["experiment", "baseline_id", "candidate_id"]]
        .itertuples(index=False, name=None)
    )


def test_analysis_fails_clearly_when_a_required_canonical_file_is_missing(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    (raw_dir / "qwen38_bridge.jsonl").unlink()

    with pytest.raises(ValueError, match="required canonical raw file.*qwen38_bridge.jsonl"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_failed_record_in_a_canonical_file_still_blocks_completion(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    records = complete_formal_records(coverage)
    records[0]["status"] = "error"
    raw_dir = write_raw_input_fixture(tmp_path, records)

    gate = analyze(raw_dir, tmp_path / "aggregated", tmp_path)

    assert gate["passed"] is False
    assert gate["failure_record_count"] == 1
    assert "formal_failure_records_present" in gate["failing_conditions"]


def test_by_config_task_includes_median_latency_ttft_and_vram_measures():
    records = pd.DataFrame([
        {"config_id": "cfg", "task": "code", "status": "ok",
         "predicted_per_second": 10.0, "ttft_client_ms": 100.0,
         "total_client_ms": 1000.0,
         "vram_before_mb": 1000, "vram_loaded_mb": 8000, "vram_peak_mb": 8500},
        {"config_id": "cfg", "task": "code", "status": "ok",
         "predicted_per_second": 30.0, "ttft_client_ms": 300.0,
         "total_client_ms": 3000.0,
         "vram_before_mb": 1100, "vram_loaded_mb": 8200, "vram_peak_mb": 8700},
    ])

    row = _by_config_task(records).iloc[0]

    assert row["tok_s_median"] == pytest.approx(20.0)
    assert row["ttft_client_ms_median"] == pytest.approx(200.0)
    assert row["total_client_ms_median"] == pytest.approx(2000.0)
    assert row["vram_loaded_mb_median"] == pytest.approx(8100.0)
    assert row["vram_peak_mb_median"] == pytest.approx(8600.0)
    assert row["vram_load_delta_mb_median"] == pytest.approx(7050.0)
    assert row["vram_peak_delta_mb_median"] == pytest.approx(7550.0)
    assert row["draft_activity_rows"] == 0
    assert row["draft_activity_fraction"] == pytest.approx(0.0)


def counter_coverage():
    return {"config_methods": pd.DataFrame([
        {"experiment": "core", "config_id": "base", "spec_type": "none"},
        {"experiment": "core", "config_id": "mtp", "spec_type": "draft-mtp"},
        {"experiment": "bridge", "config_id": "ng8", "spec_type": "ngram-mod"},
        {"experiment": "bridge", "config_id": "ng14", "spec_type": "ngram-mod"},
    ])}


def valid_counter_records():
    return pd.DataFrame([
        {"experiment": "core", "config_id": "mtp", "task": "code",
         "status": "ok", "draft_n": 4, "draft_n_accepted": 3},
        {"experiment": "bridge", "config_id": "ng8", "task": "code",
         "status": "ok", "draft_n": 8, "draft_n_accepted": 6},
        {"experiment": "bridge", "config_id": "ng8", "task": "json_extract",
         "status": "ok", "draft_n": 0, "draft_n_accepted": 0},
        {"experiment": "bridge", "config_id": "ng14", "task": "code",
         "status": "ok", "draft_n": 5, "draft_n_accepted": 4},
        {"experiment": "bridge", "config_id": "ng14", "task": "translation_en_zh",
         "status": "ok", "draft_n": 0, "draft_n_accepted": 0},
    ])


def test_ngram_counter_gate_allows_task_zero_activity_but_requires_config_activity():
    inventory = _speculation_counter_inventory(valid_counter_records(), counter_coverage())

    assert inventory["checks"] == {
        "all_draft_model_and_mtp_rows_have_nonzero_counters": True,
        "all_ngram_rows_have_explicit_valid_counters": True,
        "all_ngram_configs_have_pooled_draft_activity": True,
        "ngram_has_overall_pooled_draft_activity": True,
    }
    zero_tasks = {
        (row["config_id"], row["task"])
        for row in inventory["ngram_task_activity"] if row["drafted_sum"] == 0
    }
    assert zero_tasks == {("ng8", "json_extract"), ("ng14", "translation_en_zh")}


def test_counter_gate_rejects_missing_strict_counters_and_inactive_ngram_config():
    records = valid_counter_records()
    records.loc[records["config_id"] == "mtp", "draft_n"] = None
    records.loc[records["config_id"] == "ng14", ["draft_n", "draft_n_accepted"]] = 0

    inventory = _speculation_counter_inventory(records, counter_coverage())

    assert inventory["checks"]["all_draft_model_and_mtp_rows_have_nonzero_counters"] is False
    assert inventory["checks"]["all_ngram_configs_have_pooled_draft_activity"] is False


def test_analysis_cli_imports_quality_module_outside_repository_cwd(tmp_path):
    project_root = tmp_path / "fixture"
    project_root.mkdir()
    coverage = write_required_coverage_fixture(project_root)
    raw_dir = write_raw_input_fixture(project_root, complete_formal_records(coverage))
    out_dir = project_root / "aggregated"
    script = Path(__file__).parents[1] / "scripts" / "analyze_extension.py"

    result = subprocess.run(
        [sys.executable, str(script), "--raw-dir", str(raw_dir),
         "--out-dir", str(out_dir), "--project-root", str(project_root)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert (out_dir / "completion_gate.json").is_file()
    assert all(b"\r\n" not in path.read_bytes() for path in out_dir.iterdir())


def test_normalization_changes_only_both_missing_ngram_counters():
    records = [
        {"spec_type": "ngram-mod", "draft_n": None, "draft_n_accepted": None},
        {"spec_type": "ngram-mod", "draft_n": None, "draft_n_accepted": 0},
        {"spec_type": "none"},
    ]

    count = _normalize_ngram_zero_counters(records)

    assert (records[0]["draft_n"], records[0]["draft_n_accepted"]) == (0, 0)
    assert records[1]["draft_n"] is None
    assert records[1]["draft_n_accepted"] == 0
    assert count == 1


def test_analysis_rejects_canonical_raw_bytes_changed_after_manifest(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    with (raw_dir / "qwen38_core.jsonl").open("a", encoding="utf-8") as file:
        file.write("{}\n")

    with pytest.raises(ValueError, match="canonical source.*(size|SHA256)"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_analysis_rejects_non_object_canonical_source_manifest(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    (tmp_path / "configs" / "qwen38_canonical_sources.json").write_text(
        "[]", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="schema_version 1"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_analysis_rejects_identity_tamper_even_if_raw_manifest_is_resealed(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    path = raw_dir / "qwen38_bridge.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(rows[0])
    record["config_sha256"] = "0" * 64
    rows[0] = json.dumps(record)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _refresh_source_manifest(tmp_path, "qwen38_bridge")

    with pytest.raises(ValueError, match="config_sha256"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


@pytest.mark.parametrize("field", [
    "prompt_sha256", "engine_commit", "engine_sha256", "model_sha256",
    "runner_commit", "run_id", "content_sha256",
])
def test_analysis_rejects_each_frozen_identity_or_content_hash_tamper(
    tmp_path, field
):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    path = raw_dir / "qwen38_core.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(rows[0])
    record[field] = "0" * len(str(record[field]))
    rows[0] = json.dumps(record)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _refresh_source_manifest(tmp_path, "qwen38_core")

    with pytest.raises(ValueError, match=field):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_analysis_rejects_record_moved_to_wrong_canonical_source(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    core_path = raw_dir / "qwen38_core.jsonl"
    bridge_path = raw_dir / "qwen38_bridge.jsonl"
    core_rows = core_path.read_text(encoding="utf-8").splitlines()
    moved = core_rows.pop(0)
    core_path.write_text("\n".join(core_rows) + "\n", encoding="utf-8")
    with bridge_path.open("a", encoding="utf-8") as file:
        file.write(moved + "\n")
    _refresh_source_manifest(tmp_path, "qwen38_core")
    _refresh_source_manifest(tmp_path, "qwen38_bridge")

    with pytest.raises(ValueError, match="source/experiment alignment"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_analysis_rejects_extra_formal_row_even_if_raw_manifest_is_resealed(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    raw_dir = write_raw_input_fixture(tmp_path, complete_formal_records(coverage))
    path = raw_dir / "qwen38_context.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    with path.open("a", encoding="utf-8") as file:
        file.write(first + "\n")
    _refresh_source_manifest(tmp_path, "qwen38_context")

    with pytest.raises(ValueError, match="exact expected schedule"):
        analyze(raw_dir, tmp_path / "aggregated", tmp_path)


def test_quality_rows_marks_frozen_javascript_prompts_explicitly_unverified(tmp_path):
    coverage = write_required_coverage_fixture(tmp_path)
    javascript_cell = coverage["request_cells"].query(
        "javascript_code == True"
    ).iloc[0]
    record = {
        **{key: javascript_cell[key] for key in (
            "experiment", "config_id", "task", "prompt_id", "epoch"
        )},
        "run_id": "js-run",
        "status": "ok",
        # The generic Python detector sees `class`, then Python parsing fails.
        "content": "class Widget { constructor() {} }",
    }

    quality = _quality_rows(pd.DataFrame([record]), coverage)

    assert pd.isna(quality.loc[0, "code_syntax_valid"])
    assert "javascript syntax explicitly unverified" in quality.loc[0, "notes"]

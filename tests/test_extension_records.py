from scripts.extension.records import make_failure_record


def test_failure_record_keeps_stage_type_message_and_provenance():
    rec = make_failure_record(
        {"run_id": "r"}, "warmup", RuntimeError("boom"), {"argv": ["server"]}, "tail"
    )

    assert rec["status"] == "error"
    assert rec["failure_stage"] == "warmup"
    assert rec["error_type"] == "RuntimeError"
    assert rec["error"] == "boom"
    assert rec["stderr_tail"] == "tail"
    assert rec["launch"]["argv"] == ["server"]
    assert rec["run_id"] == "r"

def make_failure_record(
    identity: dict,
    stage: str,
    error: BaseException,
    provenance: dict,
    stderr_tail: str | None = None,
) -> dict:
    return {
        **identity,
        "status": "error",
        "failure_stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "stderr_tail": stderr_tail,
        "launch": provenance,
    }

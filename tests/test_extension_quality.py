from scripts.extension.quality import validate_output


def test_empty_output_always_fails_nonempty_gate():
    result = validate_output("code", {}, " \n\t")

    assert result["nonempty"] is False
    assert result["code_syntax_valid"] is False


def test_json_validator_reports_direct_and_single_fence_structural_validity():
    direct = validate_output("json_extract", {}, '{"answer": 1}')
    fenced = validate_output("json_extract", {}, "```json\n{}\n```")

    assert (direct["json_direct_valid"], direct["json_fenced_valid"], direct["json_valid"]) == (
        True, False, True,
    )
    assert (fenced["json_direct_valid"], fenced["json_fenced_valid"], fenced["json_valid"]) == (
        False, True, True,
    )


def test_json_validator_rejects_prose_multiple_fences_trailing_or_malformed_payloads():
    invalid = [
        "Here is JSON:\n```json\n{}\n```",
        "```json\n{}\n```\ntrailing",
        "```json\n{}\n```\n```json\n{}\n```",
        "```json\n{\"broken\":}\n```",
        "not json",
    ]

    for content in invalid:
        result = validate_output("json_extract", {}, content)
        assert result["json_direct_valid"] is False
        assert result["json_fenced_valid"] is False
        assert result["json_valid"] is False


def test_python_validator_accepts_compilable_code_block_and_rejects_invalid_python():
    assert validate_output("code", {}, "```python\nx = 1\n```")["code_syntax_valid"] is True
    assert validate_output("code", {}, "```python\ndef broken(:\n```")["code_syntax_valid"] is False


def test_unverifiable_code_and_creative_outputs_are_not_given_false_quality_scores():
    code = validate_output("code", {}, "Here is a possible approach in prose.")
    creative = validate_output("creative_zh", {}, "一段故事")

    assert code["code_syntax_valid"] is None
    assert creative["json_valid"] is None
    assert creative["code_syntax_valid"] is None
    assert creative["nonempty"] is True

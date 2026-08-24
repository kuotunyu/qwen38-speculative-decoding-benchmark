"""Conservative, mechanically checkable output gates for extension records."""

from __future__ import annotations

import json
import re


_PYTHON_FENCE = re.compile(r"\A```(?:python|py)\s*\n(?P<code>.*?)\n?```\s*\Z", re.DOTALL | re.IGNORECASE)
_JSON_FENCE = re.compile(
    r"\A```json[ \t]*\r?\n(?P<payload>.*?)\r?\n```[ \t]*\Z",
    re.DOTALL | re.IGNORECASE,
)
_PLAIN_PYTHON = re.compile(
    r"(?m)^\s*(?:"
    r"async\s+def\s+|def\s+|class\s+|from\s+\S+\s+import\s+|import\s+\S+|"
    r"if\s+.+:|elif\s+.+:|else:|for\s+.+\s+in\s+.+:|while\s+.+:|try:|"
    r"except(?:\s+.+)?:|finally:|with\s+.+:|return\b|yield\b|"
    r"[A-Za-z_]\w*\s*=(?!=)"
    r")"
)


def _python_candidate(content: str) -> tuple[str | None, str | None]:
    """Return code only when its boundaries/language can be identified exactly."""
    fenced = _PYTHON_FENCE.fullmatch(content.strip())
    if fenced:
        return fenced.group("code"), "Python fenced block"
    if _PLAIN_PYTHON.search(content):
        return content, "plainly Python-like output"
    return None, None


def validate_output(task: str, prompt: dict, content: str) -> dict:
    """Report only mechanical checks; this deliberately makes no semantic claim.

    ``prompt`` remains part of the public boundary for future task metadata, but
    is not inspected: currently no prompt-specific semantic criterion is
    measured by this validator.
    """
    del prompt
    text = content if isinstance(content, str) else ""
    nonempty = bool(text.strip())
    result = {
        "nonempty": nonempty,
        "json_valid": None,
        "json_direct_valid": None,
        "json_fenced_valid": None,
        "code_syntax_valid": None,
        "notes": [],
    }
    if not nonempty:
        result["notes"].append("empty output")
        if task == "json_extract":
            result["json_valid"] = False
            result["json_direct_valid"] = False
            result["json_fenced_valid"] = False
        if task == "code":
            result["code_syntax_valid"] = False
        return result

    if task == "json_extract":
        result["json_direct_valid"] = False
        result["json_fenced_valid"] = False
        try:
            json.loads(text)
        except (TypeError, json.JSONDecodeError):
            fenced = _JSON_FENCE.fullmatch(text.strip())
            if fenced is None:
                result["json_valid"] = False
                result["notes"].append("output is neither direct JSON nor one complete JSON fence")
            else:
                try:
                    json.loads(fenced.group("payload"))
                except (TypeError, json.JSONDecodeError):
                    result["json_valid"] = False
                    result["notes"].append("single JSON fence payload is malformed")
                else:
                    result["json_valid"] = True
                    result["json_fenced_valid"] = True
                    result["notes"].append("single complete JSON fence payload parsed")
        else:
            result["json_valid"] = True
            result["json_direct_valid"] = True
            result["notes"].append("direct JSON parsed")

    if task == "code":
        candidate, source = _python_candidate(text)
        if candidate is None:
            result["notes"].append("Python syntax not applicable: no unambiguous Python extraction")
        else:
            try:
                compile(candidate, "<model-output>", "exec")
            except SyntaxError as error:
                result["code_syntax_valid"] = False
                result["notes"].append(f"{source} has invalid Python syntax: {error.msg}")
            else:
                result["code_syntax_valid"] = True
                result["notes"].append(f"{source} compiled")

    if task in {"translation_en_zh", "creative_zh"}:
        result["notes"].append("only nonempty output was measured; no semantic quality score")
    return result

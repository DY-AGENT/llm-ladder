"""Deterministic pass/fail checks for model answers. No judge model involved."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


class CheckError(ValueError):
    """The check definition itself is invalid."""


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks (and an unterminated leading one)."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _norm(text: str, spec: dict) -> str:
    if spec.get("ignore_case", True):
        text = text.lower()
    if spec.get("collapse_space", True):
        text = " ".join(text.split())
    return text


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else [value]


def _exact(answer: str, spec: dict) -> tuple[bool, str]:
    want = _norm(str(spec["value"]), spec)
    got = _norm(answer, spec).strip(" .!\"'`")
    return got == want.strip(" .!\"'`"), f"expected exactly {spec['value']!r}"


def _contains(answer: str, spec: dict) -> tuple[bool, str]:
    got = _norm(answer, spec)
    missing = [v for v in _as_list(spec["value"]) if _norm(str(v), spec) not in got]
    return not missing, f"missing {missing!r}" if missing else "ok"


def _any_of(answer: str, spec: dict) -> tuple[bool, str]:
    got = _norm(answer, spec)
    options = _as_list(spec["value"])
    return any(_norm(str(v), spec) in got for v in options), f"none of {options!r} found"


def _not_contains(answer: str, spec: dict) -> tuple[bool, str]:
    got = _norm(answer, spec)
    found = [v for v in _as_list(spec["value"]) if _norm(str(v), spec) in got]
    return not found, f"must not contain {found!r}" if found else "ok"


def _regex(answer: str, spec: dict) -> tuple[bool, str]:
    flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
    try:
        ok = re.search(spec["value"], answer, flags | re.MULTILINE) is not None
    except re.error as exc:
        raise CheckError(f"bad regex {spec['value']!r}: {exc}") from exc
    return ok, f"no match for /{spec['value']}/"


def _number(answer: str, spec: dict) -> tuple[bool, str]:
    nums = _NUMBER_RE.findall(answer)
    if not nums:
        return False, "no number in answer"
    pick = nums[0] if spec.get("pick") == "first" else nums[-1]
    try:
        got = float(pick.replace(",", ""))
    except ValueError:
        return False, f"could not read {pick!r}"
    want = float(spec["value"])
    tol = float(spec.get("tolerance", 1e-9))
    return abs(got - want) <= tol, f"expected {want:g}, got {got:g}"


def _extract_json(answer: str) -> Any:
    fence = re.search(r"```(?:json)?\s*(.*?)```", answer, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    candidates.append(answer)
    for text in candidates:
        text = text.strip()
        try:
            return json.loads(text)
        except ValueError:
            pass
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start, end = text.find(open_ch), text.rfind(close_ch)
            if 0 <= start < end:
                try:
                    return json.loads(text[start:end + 1])
                except ValueError:
                    continue
    raise ValueError("no JSON found")


def _json(answer: str, spec: dict) -> tuple[bool, str]:
    try:
        data = _extract_json(answer)
    except ValueError:
        return False, "answer is not valid JSON"
    for key in spec.get("required", []):
        if not isinstance(data, dict) or key not in data:
            return False, f"JSON lacks key {key!r}"
    for key, want in (spec.get("equals") or {}).items():
        if not isinstance(data, dict) or data.get(key) != want:
            got = data.get(key) if isinstance(data, dict) else None
            return False, f"JSON {key!r} is {got!r}, expected {want!r}"
    if "length" in spec and (not isinstance(data, list) or len(data) != spec["length"]):
        return False, f"expected a JSON list of {spec['length']} items"
    return True, "ok"


def _max_chars(answer: str, spec: dict) -> tuple[bool, str]:
    return len(answer) <= int(spec["value"]), f"{len(answer)} chars > {spec['value']}"


def _min_chars(answer: str, spec: dict) -> tuple[bool, str]:
    return len(answer) >= int(spec["value"]), f"{len(answer)} chars < {spec['value']}"


def _lines(answer: str, spec: dict) -> tuple[bool, str]:
    n = len([ln for ln in answer.splitlines() if ln.strip()])
    return n == int(spec["value"]), f"{n} non-empty lines, expected {spec['value']}"


def _all(answer: str, spec: dict) -> tuple[bool, str]:
    for sub in spec["checks"]:
        ok, why = run_check(answer, sub)
        if not ok:
            return False, why
    return True, "ok"


def _any(answer: str, spec: dict) -> tuple[bool, str]:
    reasons = []
    for sub in spec["checks"]:
        ok, why = run_check(answer, sub)
        if ok:
            return True, "ok"
        reasons.append(why)
    return False, " / ".join(reasons)


CHECKS: dict[str, Callable[[str, dict], tuple[bool, str]]] = {
    "exact": _exact,
    "contains": _contains,
    "any_of": _any_of,
    "not_contains": _not_contains,
    "regex": _regex,
    "number": _number,
    "json": _json,
    "max_chars": _max_chars,
    "min_chars": _min_chars,
    "lines": _lines,
    "all": _all,
    "any": _any,
}


def run_check(answer: str, spec: dict) -> tuple[bool, str]:
    """Return (passed, reason)."""
    kind = spec.get("type")
    if kind not in CHECKS:
        raise CheckError(f"unknown check type {kind!r}; known: {', '.join(CHECKS)}")
    try:
        ok, why = CHECKS[kind](answer, spec)
    except KeyError as exc:
        raise CheckError(f"check {kind!r} needs field {exc}") from exc
    return ok, "ok" if ok else why


def validate_check(spec: Any, where: str = "") -> None:
    """Raise CheckError early for unknown check types (recursing into all/any)."""
    prefix = f"task {where!r}: " if where else ""
    if not isinstance(spec, dict) or spec.get("type") not in CHECKS:
        kind = spec.get("type") if isinstance(spec, dict) else spec
        raise CheckError(f"{prefix}unknown check type {kind!r}; known: {', '.join(CHECKS)}")
    if spec["type"] in ("all", "any"):
        if not isinstance(spec.get("checks"), list) or not spec["checks"]:
            raise CheckError(f"{prefix}'{spec['type']}' needs a non-empty 'checks' list")
        for sub in spec["checks"]:
            validate_check(sub, where)

"""Check a model's JSON answer against the schema it was asked for, before it is used or saved.

Covers the JSON Schema subset the prompts use: type (including ["x", "null"]),
properties, required, items, enum. Harmless slips are normalized: code fences
around the JSON, keys the schema does not list (dropped), numbers or booleans
sent as strings, a whole float where an integer is due, an enum value in the
wrong letter case. Anything else is reported as an error, and the answer is
neither used nor cached.
"""
from __future__ import annotations

import json
import re

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_json_text(text: str):
    """Parse a model reply as JSON, tolerating code fences or text around one object."""
    if text is None:
        raise ValueError("empty reply")
    t = text.strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start:end + 1])
        raise


def check(value, schema: dict, path: str = "$"):
    """Return (normalized value, list of error strings)."""
    errors: list[str] = []
    out = _check(value, schema or {}, path, errors)
    return out, errors


def _types(schema):
    t = schema.get("type")
    if t is None:
        return []
    return list(t) if isinstance(t, list) else [t]


def _check(v, schema, path, errors):
    types = _types(schema)
    if v is None:
        if not types or "null" in types:
            return None
        if "enum" in schema and None in schema["enum"]:
            return None
        errors.append(f"{path}: null is not allowed")
        return None
    for t in [x for x in types if x != "null"] or [None]:
        ok, nv = _coerce(v, t)
        if ok:
            v = nv
            break
    else:
        errors.append(f"{path}: expected {'/'.join(types)}, got {type(v).__name__}")
        return v
    if "enum" in schema:
        allowed = [e for e in schema["enum"] if e is not None]
        if v not in allowed:
            match = [e for e in allowed if isinstance(e, str) and isinstance(v, str) and e.lower() == v.strip().lower()]
            if match:
                v = match[0]
            else:
                errors.append(f"{path}: {v!r} is not one of {allowed}")
    if isinstance(v, dict) and "properties" in schema:
        props = schema["properties"]
        out = {}
        for k, sub in props.items():
            if k in v:
                out[k] = _check(v[k], sub, f"{path}.{k}", errors)
            elif k in schema.get("required", []):
                if "null" in _types(sub):
                    out[k] = None  # a nullable field the model left out means "none"
                else:
                    errors.append(f"{path}: missing {k}")
        return out  # keys the schema does not list are dropped
    if isinstance(v, list) and "items" in schema:
        return [_check(x, schema["items"], f"{path}[{i}]", errors) for i, x in enumerate(v)]
    return v


def _coerce(v, t):
    if t is None:
        return True, v
    if t == "object":
        return isinstance(v, dict), v
    if t == "array":
        return isinstance(v, list), v
    if t == "string":
        if isinstance(v, str):
            return True, v
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return True, str(v)
        return False, v
    if t == "boolean":
        if isinstance(v, bool):
            return True, v
        if isinstance(v, str) and v.strip().lower() in ("true", "false"):
            return True, v.strip().lower() == "true"
        return False, v
    if t in ("integer", "number"):
        if isinstance(v, bool):
            return False, v
        if isinstance(v, str):
            try:
                v = float(v.strip().replace(",", ""))
            except ValueError:
                return False, v
        if not isinstance(v, (int, float)):
            return False, v
        if t == "integer":
            if isinstance(v, float):
                if not v.is_integer():
                    return False, v
                v = int(v)
            return True, v
        return True, v
    return True, v

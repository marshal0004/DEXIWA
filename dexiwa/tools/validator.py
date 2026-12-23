"""Tiny JSON-schema validator (subset) — no external dependencies.

Contract (spec, checked by tests/test_validator.py):
- validate(args, schema) returns (True, "") when args satisfies schema,
  else (False, human_explanation).
- Supported checks: type (string/integer/number/boolean/array/object),
  required, enum, minimum/maximum, minLength/maxLength,
  properties (recursive), additionalProperties forbidden when False,
  items (applied to each element), minItems/maxItems.
- integer accepts ints but NOT bools (bool is a subclass of int in Python).
- number accepts int and float but NOT bool.
- Never raises for bad input — bad input is a validation failure.
- An unsupported schema keyword is ignored, not an error.
"""

from __future__ import annotations

from typing import Any

TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _type_ok(value: Any, t: str) -> bool:
    cls = TYPES.get(t)
    if cls is None:
        return True  # unknown type keyword: ignore (per contract)
    if isinstance(value, bool):
        return t == "boolean"
    return isinstance(value, cls)


def validate(value: Any, schema: dict | None, path: str = "args") -> tuple[bool, str]:
    if not isinstance(schema, dict):
        return True, ""  # no schema = anything goes
    if "type" in schema and not _type_ok(value, schema["type"]):
        return False, f"{path}: expected {schema['type']}, got {type(value).__name__}"
    if "enum" in schema and value not in schema["enum"]:
        return False, f"{path}: {value!r} not in {schema['enum']}"
    t = schema.get("type")
    if t == "string" and isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False, f"{path}: shorter than {schema['minLength']}"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False, f"{path}: longer than {schema['maxLength']}"
    if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False, f"{path}: {value} < minimum {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return False, f"{path}: {value} > maximum {schema['maximum']}"
    if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False, f"{path}: {value} < minimum {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return False, f"{path}: {value} > maximum {schema['maximum']}"
    if t == "array" and isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False, f"{path}: needs >= {schema['minItems']} items"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False, f"{path}: needs <= {schema['maxItems']} items"
        if "items" in schema:
            for i, item in enumerate(value):
                ok, err = validate(item, schema["items"], f"{path}[{i}]")
                if not ok:
                    return ok, err
    if t == "object" and isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                return False, f"{path}: missing required '{req}'"
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    return False, f"{path}: unknown property '{key}'"
        for key, sub in props.items():
            if key in value:
                ok, err = validate(value[key], sub, f"{path}.{key}")
                if not ok:
                    return ok, err
    return True, ""

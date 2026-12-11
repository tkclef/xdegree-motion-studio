"""Loads the shared JSON Schemas (shared/schemas) and builds validators.

Lookup order: $XDMS_SCHEMA_DIR, then the nearest ancestor directory containing shared/schemas.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

FRAME = "frame-record.schema.json"
MANIFEST = "session-manifest.schema.json"
IPC = "ipc-message.schema.json"
HAND = "hand-record.schema.json"


def schema_dir() -> Path:
    env = os.environ.get("XDMS_SCHEMA_DIR")
    if env:
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        cand = parent / "shared" / "schemas"
        if (cand / FRAME).is_file():
            return cand
    raise FileNotFoundError("Could not locate shared/schemas. Set XDMS_SCHEMA_DIR.")


@lru_cache(maxsize=1)
def _validators() -> dict[str, Draft202012Validator]:
    d = schema_dir()
    schemas = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.schema.json")}
    registry: Registry = Registry().with_resources(
        [(s["$id"], Resource.from_contents(s)) for s in schemas.values()])
    out = {}
    for name, s in schemas.items():
        Draft202012Validator.check_schema(s)
        out[name] = Draft202012Validator(s, registry=registry)
    return out


def validator(name: str) -> Draft202012Validator:
    return _validators()[name]


def first_error(name: str, instance: object) -> str | None:
    errs = sorted(validator(name).iter_errors(instance), key=lambda e: list(e.absolute_path))
    if not errs:
        return None
    e = errs[0]
    path = "/".join(str(p) for p in e.absolute_path) or "(root)"
    return f"{path}: {e.message[:300]}"

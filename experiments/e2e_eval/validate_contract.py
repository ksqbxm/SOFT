# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema>=4.18,<5"]
# ///
"""Validate a frozen v4 spec, measurement, or collection without GPU or network access."""

import argparse
from functools import lru_cache
from pathlib import Path

from config import digest, read_json, validate_spec
from evidence import validate_continuous_policies

CONTRACT = Path(__file__).with_name("contracts") / "v4"


@lru_cache(maxsize=2)
def validator(kind):
    try:
        from jsonschema import Draft202012Validator
        from referencing import Registry, Resource
    except ImportError as error:
        raise ValueError("v4 schema validation requires jsonschema>=4.18 (see atomic256.md)") from error

    registry = Registry()
    for name in ("spec", "measurements"):
        file = CONTRACT / f"{name}.schema.json"
        schema = read_json(file)
        Draft202012Validator.check_schema(schema)
        registry = registry.with_resource(file.as_uri(), Resource.from_contents(schema))
    uri = (CONTRACT / f"{kind}.schema.json").as_uri()
    return Draft202012Validator({"$ref": uri}, registry=registry)


def validate_document(kind, data):
    error = next(validator(kind).iter_errors(data), None)
    if error is not None:
        while error.context:
            error = max(error.context, key=lambda exc: len(exc.absolute_path))
        raise ValueError(f"{kind} schema at {error.json_path}: {error.message}")
    if kind == "spec":
        validate_spec(data)
        if data["config_id"] != digest({k: v for k, v in data.items() if k != "config_id"}):
            raise ValueError("spec config_id mismatch")
    else:
        for record in data.get("records", [data]):
            validate_continuous_policies(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("spec", "measurements"))
    p.add_argument("file", type=Path)
    args = p.parse_args()
    validate_document(args.kind, read_json(args.file))
    print("valid")

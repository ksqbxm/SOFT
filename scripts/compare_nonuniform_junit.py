"""Compare two complete nonuniform CPU suite runs by pytest node ID (xunit1)."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def read_suite(path):
    root = ET.parse(path).getroot()
    if root.tag == "testsuites" and len(root) == 1:
        root = root[0]
    if root.tag != "testsuite":
        raise ValueError(f"{path}: expected one pytest invocation")
    rows = {}
    files = set()
    for case in root.findall("testcase"):
        filename = case.get("file", "").replace("\\", "/")
        if not filename.startswith("tests/unit_tests/nonuniform/"):
            raise ValueError(f"{path}: missing nonuniform file path (use -o junit_family=xunit1)")
        parts = case.get("classname", "").split(".")
        module = Path(filename).stem
        if module not in parts:
            raise ValueError(f"{path}: collection error or missing test class path: {filename}")
        node = "::".join([filename, *parts[parts.index(module) + 1:], case.attrib["name"]])
        if node in rows:
            raise ValueError(f"{path}: duplicate node ID {node}")
        files.add(filename)
        rows[node] = next((tag for tag in ("error", "failure", "skipped")
                           if case.find(tag) is not None), "passed")
    if not rows or len(rows) != int(root.attrib["tests"]):
        raise ValueError(f"{path}: incomplete or empty suite")
    return rows, files


def compare(baseline, candidate):
    old, old_files = read_suite(baseline)
    new, new_files = read_suite(candidate)
    if old_files != new_files or len(old_files) != 10:
        raise ValueError("both suites must cover the same ten nonuniform CPU test files")
    changed = [{"nodeid": node, "before": old.get(node), "after": new.get(node)}
               for node in sorted(old.keys() | new.keys()) if old.get(node) != new.get(node)]
    return {"baseline": dict(Counter(old.values())), "candidate": dict(Counter(new.values())),
            "changes": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))

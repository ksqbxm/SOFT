# recovery_decision — the offline exact planner

This package compiles, offline, the decision table the online recovery
engine serves: for every reachable `(source layout, failed ranks)` identity
the certified-argmax recovery action, enumerated to the configured
`--recovery-coverage-depth` / `--recovery-coverage-cardinality`.

## The embedded Rust kernel (`walk_core_py`)

`quotient.py` imports the native module `walk_core_py` (the lazy
best-first shape enumerator). The binary is a BUILD ARTIFACT, never
committed: it lands at `megatron/core/recovery_decision/walk_core_py.so`,
which the tree's `*.so` rule ignores. It is built **abi3** (one binary
for every supported CPython ≥ 3.10 on x86-64 Linux).

Build it from the outer repository root (the only supported path):

```bash
scripts/recovery/build_walk_core.sh
```

which is a single `cargo build --release` at
`megatron/core/recovery_decision/rust` plus the install copy. Requirements:
`rustc` ≥ 1.75; dependencies are pinned in `Cargo.lock` (a fresh clone
fetches them from crates.io on the first build). If the module is missing —
the default state of a fresh clone — every planner compile fails at import
with `ModuleNotFoundError: walk_core_py` — run the script above.

## Calibration harness

The measurement table the compile prices against is produced by the
calibration driver in the outer repository
(`hcu_megatron/features_manager/nonuniform/nonuniform_calibration_driver.py`);
see its module docstring for the run-config schema. A frozen calibration
artifact carries the run fingerprint it was measured under and is refused by
any compile whose own fingerprint differs — a bare table (fingerprint-less)
is accepted only by test harnesses calling `load_measurement_table` without
one.

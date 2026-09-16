#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# The ONE build path for the embedded walk_core kernel (in-repo single
# command, no maturin). One cargo invocation at the workspace root produces
# both artifacts — the measurement CLI (target/release/walk_core, the
# differential gate binary) and the Python extension
# (target/release/libwalk_core_py.so) — and this script installs the
# extension into the package tree under its module name.
# There is no other supported way to produce walk_core_py.so.
#
# DCU port note: the kernel lives inside the nested Megatron-LM checkout
# (Megatron-LM/megatron/core/recovery_decision/rust), so the paths resolve
# through the Megatron-LM root, not the outer repository root.

set -euo pipefail

MEGATRON_LM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../Megatron-LM" && pwd)"
RUST_DIR="${MEGATRON_LM_ROOT}/megatron/core/recovery_decision/rust"
BUILT_SO="${RUST_DIR}/target/release/libwalk_core_py.so"
INSTALLED_SO="${MEGATRON_LM_ROOT}/megatron/core/recovery_decision/walk_core_py.so"

cd "${RUST_DIR}"
echo "rustc: $(rustc --version)"
echo "cargo: $(cargo --version)"
cargo build --release

if [[ ! -f "${BUILT_SO}" ]]; then
    echo "error: cargo produced no ${BUILT_SO}" >&2
    exit 1
fi

built_hash="$(sha256sum "${BUILT_SO}" | cut -d' ' -f1)"
if [[ -f "${INSTALLED_SO}" ]]; then
    installed_hash="$(sha256sum "${INSTALLED_SO}" | cut -d' ' -f1)"
else
    installed_hash="<missing>"
fi

if [[ "${built_hash}" == "${installed_hash}" ]]; then
    echo "walk_core_py.so: unchanged (${built_hash:0:16}...)"
else
    cp "${BUILT_SO}" "${INSTALLED_SO}"
    echo "walk_core_py.so: updated ${installed_hash:0:16}... -> ${built_hash:0:16}..."
fi
echo "artifacts: ${RUST_DIR}/target/release/walk_core (CLI) + ${INSTALLED_SO}"

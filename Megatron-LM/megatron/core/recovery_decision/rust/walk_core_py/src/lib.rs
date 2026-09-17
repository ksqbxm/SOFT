// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

//! The PyO3 embedding surface: the walk_core kernel as a Python-importable
//! stream (`walk_core_py.Stream`) with the production consumer contract of
//! `quotient.QuotientStream` — the emitted-prefix replay/extension seam
//! (`next_step` / `emitted_at` / `bound_at`) and the diagnostic counters.
//!
//! This is a standalone cdylib crate over the `walk_core` rlib (no feature
//! flags): one `cargo build --release` at the workspace root yields both
//! this extension and the measurement CLI. The Python adapter (in
//! `quotient.py`) owns Shape construction, keeping this surface data-only.

use pyo3::prelude::*;

use walk_core::{Stream, Tables};

#[pyclass(name = "Stream")]
struct PyStream {
    inner: Stream,
}

#[pymethods]
impl PyStream {
    #[new]
    #[pyo3(signature = (num_ranks, num_layers, total_microbatches, allowed, unit, erl_q, erl_f, micro_batch_size=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_ranks: usize,
        num_layers: usize,
        total_microbatches: usize,
        allowed: Option<Vec<usize>>,
        unit: Vec<f64>,
        erl_q: Vec<f64>,
        erl_f: Vec<f64>,
        micro_batch_size: f64,
    ) -> PyResult<PyStream> {
        if erl_q.len() != erl_f.len() || erl_q.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "erl factor grid: erl_q and erl_f must be equal-length and non-empty",
            ));
        }
        let sizes = allowed.unwrap_or_else(|| (1..=num_ranks).collect());
        let tables = Tables { unit, erl_q, erl_f, micro_batch_size };
        let inner = Stream::new(num_ranks, num_layers, total_microbatches, &sizes, tables);
        Ok(PyStream { inner })
    }

    /// Fold one arming threshold into the capacity prune's floor (the
    /// loosest ever seen); pruning derives from the floor, never from the
    /// per-step stop threshold.
    #[pyo3(signature = (threshold=None))]
    fn arm_prune_floor(&mut self, threshold: Option<f64>) {
        self.inner.arm_prune_floor(threshold);
    }

    /// The prune floor this stream has ever armed with (None: never armed).
    #[getter]
    fn prune_floor(&self) -> Option<f64> {
        self.inner.prune_floor()
    }

    /// Extend the emitted prefix by one member. Returns False when the
    /// stream ends (exhausted or bulk-stopped at `stop_below`).
    #[pyo3(signature = (stop_below=None))]
    fn next_step(&mut self, stop_below: Option<f64>) -> PyResult<bool> {
        // A kernel invariant breach must surface as a Python exception, not
        // abort the interpreter: panics do not cross the FFI boundary
        // cleanly on every backend.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.inner.next_member(stop_below)
        }))
        .map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "walk_core kernel panicked advancing the stream (internal invariant breach)",
            )
        })
    }

    /// The emitted row at `position`: (position, bound, profiles) where
    /// profiles is the canonical (rank-descending) [(sizes, cut), ...].
    /// Unranks on demand from the interval ledger (the emitted prefix is
    /// stored as runs, never as members).
    fn emitted_at(
        &mut self,
        position: usize,
    ) -> PyResult<(usize, f64, Vec<(Vec<usize>, Vec<usize>)>)> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.inner.emitted_row(position as u64)
        }))
        .map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "walk_core kernel panicked unranking the emitted prefix",
            )
        })?
        .map(|(bound, profiles)| (position, bound, profiles))
        .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err(position))
    }

    fn bound_at(&self, position: usize) -> Option<f64> {
        self.inner.bound_at_position(position as u64)
    }

    /// Reset the bulk-tail stop latch before a fresh walk.
    fn reset_stop(&mut self) {
        self.inner.stopped_below = None;
    }

    #[getter]
    fn emitted_len(&self) -> u64 {
        self.inner.emitted_len()
    }

    #[getter]
    fn emitted_runs(&self) -> usize {
        self.inner.emitted_runs_count()
    }

    #[getter]
    fn class_intervals(&self) -> u64 {
        self.inner.classes_intervals_total()
    }

    #[getter]
    fn class_members(&self) -> u64 {
        self.inner.class_members_total()
    }

    #[getter]
    fn stopped_below(&self) -> Option<f64> {
        self.inner.stopped_below
    }

    #[getter]
    fn exhausted(&self) -> bool {
        self.inner.exhausted
    }

    #[getter]
    fn clusters_seen(&self) -> u64 {
        self.inner.clusters_seen
    }

    #[getter]
    fn members_emitted(&self) -> u64 {
        self.inner.members_emitted
    }
}

#[pymodule]
fn walk_core_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStream>()?;
    Ok(())
}

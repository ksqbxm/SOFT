"""Calibration library tests (design doc §8): sections, digests, versioned
margins, EWMA backfill discipline (bounds never silently updated).
"""

import pytest
from megatron.core.recovery_decision.calibration import (CalibrationLibrary,
                                                         hw_digest,
                                                         library_filename)
from recovery_decision_test_utils import param_schema_for_layers


class TestLibrary:
    def test_create_save_load_round_trip(self, tmp_path):
        schema = param_schema_for_layers(4)
        lib = CalibrationLibrary.create(
            param_schema=schema, hw="abcd1234", root=str(tmp_path)
        )
        lib.upsert("compute", "theta", {"1": 10.0})
        lib.write_margin_version(
            method="empirical", delta_t_s=0.4, alpha=None, n=8,
            inflation=1.2, note="v1 max x 1.2",
        )
        lib.save()
        loaded = CalibrationLibrary.load(lib.path)
        assert loaded["compute"]["theta"] == {"1": 10.0}
        assert loaded.active_margin["delta_t_s"] == 0.4

    def test_load_rejects_missing_sections(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"version": 1}')
        with pytest.raises(ValueError, match="missing sections"):
            CalibrationLibrary.load(str(path))

    def test_filename_carries_both_digests(self):
        schema = param_schema_for_layers(4)
        name = library_filename(schema, "deadbeef12345678")
        assert name.startswith("calibration_")
        assert name.endswith("_deadbeef12345678.json")
        # Same schema -> same name; different schema -> different name.
        assert name == library_filename(param_schema_for_layers(4), "deadbeef12345678")
        assert name != library_filename(param_schema_for_layers(3), "deadbeef12345678")

    def test_hw_digest_stable_per_context(self):
        a = hw_digest(seq_length=4096, micro_batch_size=1)
        b = hw_digest(seq_length=4096, micro_batch_size=1)
        c = hw_digest(seq_length=2048, micro_batch_size=1)
        assert a == b and a != c and len(a) == 16

    def test_library_path_is_host_independent(self, monkeypatch):
        # Every survivor decides independently; nodes must read the SAME
        # library file or their decisions diverge.
        schema = param_schema_for_layers(4)
        paths = []
        for host in ("node-a", "node-b"):
            monkeypatch.setattr("platform.node", lambda host=host: host)
            paths.append(
                library_filename(schema, hw_digest(seq_length=4096, micro_batch_size=1))
            )
        assert paths[0] == paths[1]


class TestBackfillDiscipline:
    def test_ewma_updates_l2_sections(self, tmp_path):
        lib = CalibrationLibrary.create(
            param_schema=param_schema_for_layers(4), hw="x", root=str(tmp_path)
        )
        lib.ewma_update("pipeline", "rho_sync", 0.5)
        lib.ewma_update("pipeline", "rho_sync", 0.3)
        entry = lib["pipeline"]["rho_sync"]
        assert entry["n"] == 2
        assert entry["value"] == pytest.approx(0.5 * 0.7 + 0.3 * 0.3)

    def test_bounds_rejects_silent_backfill(self, tmp_path):
        lib = CalibrationLibrary.create(
            param_schema=param_schema_for_layers(4), hw="x", root=str(tmp_path)
        )
        with pytest.raises(ValueError, match="versioned writes"):
            lib.ewma_update("bounds", "margin", 0.1)
        with pytest.raises(ValueError, match="versioned writes"):
            lib.append_sample("bounds", "margin", 0.1)

    def test_margin_version_rollback(self, tmp_path):
        lib = CalibrationLibrary.create(
            param_schema=param_schema_for_layers(4), hw="x", root=str(tmp_path)
        )
        lib.write_margin_version(
            method="empirical", delta_t_s=0.4, alpha=None, n=8, inflation=1.2,
            note="first",
        )
        lib.write_margin_version(
            method="split-conformal", delta_t_s=0.31, alpha=0.1, n=11,
            inflation=1.0, note="second",
        )
        assert lib.active_margin["method"] == "split-conformal"
        assert lib.rollback_margin() is True
        assert lib.active_margin["method"] == "empirical"
        assert lib.rollback_margin() is False  # cannot roll past version 1

    def test_sample_cap(self, tmp_path):
        lib = CalibrationLibrary.create(
            param_schema=param_schema_for_layers(4), hw="x", root=str(tmp_path)
        )
        for i in range(250):
            lib.append_sample("recovery", "delta_r_samples", i, cap=200)
        assert len(lib["recovery"]["delta_r_samples"]) == 200
        assert lib["recovery"]["delta_r_samples"][-1] == 249

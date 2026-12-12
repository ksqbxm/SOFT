"""Calibration library (design doc §8): five sections, digested filenames.

``calibration_{param_schema_digest}_{hw_digest}.json`` with sections
``compute`` (theta/delta/roles), ``comm`` (BW matrices, contended curves,
reshard pricing), ``pipeline`` (rho_sync, t_residual, simulator params),
``recovery`` (W_const samples, W_var slope, rho_overlap, z_i, Delta_R
accumulation), ``bounds`` (physical-track spec entries + versioned margin
entries). The param-schema digest reuses the migration planner's function;
the hardware digest covers card/DTK/env/impl/seq/mbs (no hostname: every
node must resolve the same file).

Online backfill (EWMA) touches only the L2-ish sections (compute/comm/
pipeline/recovery samples); ``bounds`` margins update by explicit versioned
writes after human review, never silently.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

from megatron.core.nonuniform_parallel_migration import param_schema_digest

SECTION_NAMES = ("compute", "comm", "pipeline", "recovery", "bounds")

CALIBRATION_LIBRARY_VERSION = 1


def hw_digest(
    *,
    seq_length: int,
    micro_batch_size: int,
    impl: str = "local",
    extra_env: tuple = (),
) -> str:
    """Stable short digest of the hardware + workload context (§8).

    Host-independent: every survivor must load the same library file, or
    the independently computed decisions diverge.
    """
    from hashlib import sha256

    parts = [
        os.environ.get("HSA_OVERRIDE_GFX_VERSION", ""),
        os.environ.get("DTK_VERSION", ""),
        os.environ.get("TORCH_COMPILE_DISABLE", "0"),
        impl,
        str(seq_length),
        str(micro_batch_size),
        *extra_env,
    ]
    return sha256("|".join(parts).encode()).hexdigest()[:16]


def library_filename(param_schema, hw: str) -> str:
    return f"calibration_{param_schema_digest(param_schema)}_{hw}.json"


@dataclass
class CalibrationLibrary:
    path: str
    data: dict = field(default_factory=dict)

    @classmethod
    def create(cls, *, param_schema, hw: str, root: str = "exp/calibration"):
        lib = cls(
            path=os.path.join(
                root, library_filename(param_schema, hw)
            ),
            data={
                "version": CALIBRATION_LIBRARY_VERSION,
                "hw_digest": hw,
                "param_schema_digest": param_schema_digest(param_schema),
            },
        )
        for section in SECTION_NAMES:
            lib.data.setdefault(section, {})
        return lib

    @classmethod
    def load(cls, path: str) -> "CalibrationLibrary":
        with open(path) as fh:
            data = json.load(fh)
        missing = [s for s in SECTION_NAMES if s not in data]
        if missing:
            raise ValueError(f"calibration library {path} missing sections {missing}")
        return cls(path=path, data=data)

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w") as fh:
            json.dump(self.data, fh, indent=2, sort_keys=True)

    # -- section access ------------------------------------------------------

    def __getitem__(self, section: str) -> dict:
        if section not in SECTION_NAMES:
            raise KeyError(f"unknown calibration section {section}")
        return self.data[section]

    def upsert(self, section: str, key: str, value: Any) -> None:
        self[section][key] = value

    # -- online backfill (L2 sections only) ----------------------------------

    def ewma_update(self, section: str, key: str, sample: float, alpha: float = 0.3) -> None:
        """EWMA backfill for compute/comm/pipeline/recovery sample entries."""
        if section == "bounds":
            raise ValueError(
                "bounds margins update only via versioned writes (design §8)"
            )
        bucket = self[section].setdefault(key, {"value": None, "n": 0})
        if bucket["value"] is None:
            bucket["value"] = float(sample)
        else:
            bucket["value"] = float(
                (1 - alpha) * bucket["value"] + alpha * float(sample)
            )
        bucket["n"] += 1

    def append_sample(self, section: str, key: str, sample: Any, cap: int = 200) -> None:
        if section == "bounds":
            raise ValueError(
                "bounds margins update only via versioned writes (design §8)"
            )
        bucket = self[section].setdefault(key, [])
        if not isinstance(bucket, list):
            raise ValueError(f"{section}.{key} is not a sample list")
        bucket.append(sample)
        if len(bucket) > cap:
            del bucket[: len(bucket) - cap]

    def write_margin_version(
        self, *, method: str, delta_t_s: float, alpha: float | None, n: int,
        inflation: float, note: str,
    ) -> int:
        """Versioned margin entry (bounds section); returns the new version."""
        bounds = self["bounds"]
        versions = bounds.setdefault("margin_versions", [])
        version = len(versions) + 1
        versions.append(
            {
                "version": version,
                "method": method,  # "empirical" | "split-conformal"
                "delta_t_s": delta_t_s,
                "alpha": alpha,
                "n": n,
                "inflation": inflation,
                "note": note,
            }
        )
        bounds["margin_active_version"] = version
        return version

    def rollback_margin(self) -> bool:
        bounds = self["bounds"]
        versions = bounds.get("margin_versions")
        if not versions or bounds.get("margin_active_version", 0) <= 1:
            return False
        bounds["margin_active_version"] -= 1
        return True

    @property
    def active_margin(self) -> dict | None:
        versions = self["bounds"].get("margin_versions") or []
        active = self["bounds"].get("margin_active_version")
        for entry in versions:
            if entry["version"] == active:
                return entry
        return None

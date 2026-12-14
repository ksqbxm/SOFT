"""Run the no-device import contract in fresh interpreters, including installed extensions."""
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiments.e2e_eval.config import ROOT
from scripts import batch4_cluster as cluster
from scripts.chain_stages import CPU_ENV


def test_flash_installed_without_device(tmp_path):
    # A real native extension can abort before an ImportError can be caught.
    # Simulate that exit in a subprocess and verify the sentinel is discoverable.
    marker = tmp_path / "loaded"
    fake = f"import os\nopen({str(marker)!r}, 'w').close()\nos._exit(134)\n"
    for name in ("flash_attn", "flash_attn_2_cuda"):
        (tmp_path / f"{name}.py").write_text(fake, encoding="utf-8")
    env = dict(os.environ, **CPU_ENV)
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(ROOT), env.get("PYTHONPATH", "")))

    def run(*args):
        return subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, text=True,
                              capture_output=True, timeout=120, stdin=subprocess.DEVNULL)

    assert run("-c", "import flash_attn_2_cuda").returncode == 134 and marker.exists()
    marker.unlink()
    for entry in ("node0-check", "t3-14b", "p3-cpu", "sync14-check", "sync14-fit", "e1_grid", "e1_fit",
                  "build_calibration_library", "check_timer_diff"):
        result = run("scripts/cpu_import_smoke.py", entry)
        assert result.returncode == 0 and "CPU import OK" in result.stdout, (entry, result.stderr)
    result = run("-c", """
import sys
from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import ROOT
events = cp.read_sequence(ROOT / 'experiments/e2e_eval/faults/A-11.json')
events['events'] = events['events'][:1]
row, = cp.replay('32b', 4, events, 600, 30.6, {})['events']
assert row['feasible'] and row['R'] > 0 and row['Q'] > 0
assert not any(name.startswith(('torch', 'megatron', 'flash_attn', 'hcu_megatron')) for name in sys.modules)
""")
    assert result.returncode == 0, result.stderr
    # Windows cannot build the Linux extension. Only stub its ABI check here.
    result = run("-c", """
from experiments.e2e_eval import dataset_helpers
from scripts.cpu_import_smoke import check
dataset_helpers.check = lambda: None
check('samples14')
""")
    assert result.returncode == 0 and "CPU torch import OK" in result.stdout, result.stderr
    assert not marker.exists()


def test_cpu_steps_unprivileged_and_preflight_first(tmp_path):
    parts = ("p3-cpu", "t3-14b")
    suite = cluster.Collection(SimpleNamespace(only=parts, output=tmp_path / "fresh", dry_run=True))
    cluster.dataset_preflight(suite, parts)
    cluster.run_matrix(suite, parts)
    checks = [row["argv"] for row in suite.plan]
    assert [row[-1] for row in checks[:2]] == list(parts)
    assert all("scripts/cpu_import_smoke.py" in row for row in checks[:2])
    assert all("experiments.e2e_eval.chain_planner" in row for row in checks[2:])
    for row in checks:
        assert "--gres=none" in row and "--privileged" not in row
        assert row.count("/opt/hyhal:/opt/hyhal:ro") == 1
        assert not any(token.startswith("--device") for token in row)
        assert all(name + "=" in row for name in CPU_ENV)


def test_sample_preflight_before_export(tmp_path, monkeypatch):
    monkeypatch.setitem(cluster.NODE_COUNTS, "samples14", 1)
    suite = cluster.Collection(SimpleNamespace(only=("samples14",), output=tmp_path / "fresh", dry_run=True))
    cluster.dataset_preflight(suite, ("samples14",))
    suite.step(1, suite.root / "export.log", "scripts/export_samples14.py", env=CPU_ENV)
    assert suite.plan[0]["argv"][-2:] == ["scripts/cpu_import_smoke.py", "samples14"]
    for step in suite.plan:
        row = step["argv"]
        assert "--gres=none" in row and "--privileged" not in row
        assert row.count("/opt/hyhal:/opt/hyhal:ro") == 1
        assert not any(arg.startswith("--device") for arg in row)
        assert all(key + "=" in row for key in CPU_ENV)


def test_failed_import_stops_before_training_or_planning(tmp_path):
    calls = []

    def fail(nodes, log, *args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(134, args)

    suite = SimpleNamespace(step=fail, root=tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        cluster.dataset_preflight(suite, ("sync14",))
    assert calls == [("scripts/cpu_import_smoke.py", "sync14-check")]

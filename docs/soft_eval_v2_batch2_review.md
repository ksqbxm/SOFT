# 第 2 批复核

## 8b、32 卡、rank 13 故障的夹具明细

在 `bb1e950` 重放 T1–T5 CPU 夹具，搜索评估 13 个可行候选并正常结束。下表使用夹具直接传入的 **Δ₃₂ = 1800 s**。若从参考 D 换算，这相当于 D = 225 s。正式默认 D = 1800 s 对应 Δ₃₂ = 14400 s。本节使用候选预测。真实 T1 的稳态测量另见 [C5 对账](soft_eval_v2_recovery_probes.md)。GBS = 32，microbatch size = 1。层从 0 开始编号，区间采用左闭右开。

| 选中布局 | 各流水段 TP 宽度 | 各流水段层区间 | 稳态 microbatch | 副本流水线完成时间（s） | 副本内单卡预测峰值（GiB） |
|---|---|---|---:|---:|---:|
| 副本 0，rank 13 故障 | 2, 2, 2, 2, 2, 2, 2, **1** | [0,5), [5,10), [10,15), [15,20), [20,25), [25,30), [30,35), [35,36) | 15 | 2.220816 | 35.890974 |
| 副本 1，健康 | 4, 4, 4, **4** | [0,10), [10,20), [20,30), [30,36) | 17 | 2.223864 | 21.946632 |

副本 0 的 `lm_head` 位于 [35,36) 段，在 rank 15 上使用 TP1。副本 1 的 `lm_head` 位于 [30,36) 段，在 rank 28–31 上使用 TP4。选中的布局使用全部 31 个幸存 rank。故障前两个副本各分 16 个 microbatch。重切后故障副本比原来少 1 个，比健康副本少 2 个。仅在恢复步，健康副本 1 承担全部 32 个 microbatch，随后使用表中的 15 / 17。同一次全局稳态 step 取两个副本流水线完成时间的最大值，再加暴露的同步与残差。本夹具后两项均为零，得到 **2.223864 s**。两个副本的峰值均在第一段，换成十进制单位分别为 38.537640 GB 和 23.565017 GB。

下表按未舍入的 J 降序排列。前五项都属于 `cost_repartition`，其副本 1 均采用上表布局。副本 0 的首段始于 0，各末端依次给出半开区间的右端。例如第一行的 5、10 对应 [0,5)、[5,10)。

| 名次 | Q（samples/s） | R（s） | J（samples） | 副本 0 各段 TP | 副本 0 各段层末端 | 稳态 microbatch（副本 0 / 1） |
|---:|---:|---:|---:|---|---|---:|
| 1 | 14.389369 | 9.395562 | 25766.020462 | 2,2,2,2,2,2,2,1 | 5,10,15,20,25,30,35,36 | 15 / 17 |
| 2 | 14.083119 | 11.018985 | 25194.905765 | 1,2,2,2,2,2,2,2 | 3,8,13,18,23,28,33,36 | 15 / 17 |
| 3 | 14.046177 | 10.378498 | 25137.759500 | 2,1,2,2,2,2,2,2 | 5,8,13,18,23,28,33,36 | 15 / 17 |
| 4 | 14.009428 | 10.332522 | 25072.632969 | 2,2,1,2,2,2,2,2 | 5,10,13,18,23,28,33,36 | 15 / 17 |
| 5 | 13.973750 | 10.326690 | 25008.861122 | 2,2,2,1,2,2,2,2 | 5,10,15,18,23,28,33,36 | 15 / 17 |

在仓库根目录复现候选和排名。每行 JSON 的 `layout.replicas[].stages[].ranks` 给出该候选的物理 rank 分组。逐副本耗时用同一搜索的 `QModel.t_compute` 对单副本布局求值，显存按同一估算器的 `for_replica_stage(stage, replica)` 在副本各段取最大值。

```bash
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
python tests/unit_tests/recovery_decision/test_calibrated_costs.py > "$RUNS/fixture-rank13.jsonl"
python -c 'import json,sys; rows=map(json.loads,open(sys.argv[1])); candidates=(r for r in rows if r["event"]=="recovery_candidate"); print(*sorted(candidates,key=lambda r:-r["J"])[:5],sep="\n")' "$RUNS/fixture-rank13.jsonl"
```


## nonuniform 的单次运行对比

所比提交为第 1 批的 2db6428 和第 2 批的 bb1e950。每个提交使用干净的独立检出、同一台主机、Python 3.13.12、PyTorch 2.14.0+cpu、pytest 9.1.1 及相同依赖，各执行一次完整的十文件测试。按文件路径排序，两次运行串行执行。pytest 的 JUnit XML 保留文件名，比较键由文件路径、类和含参数的测试名组成。每个提交只取这一份 XML。局部重试单列诊断。此前第 2 批 runbook 中的 230/28 使用首轮与定向复测合并得到。

| 提交 | 收集 | 通过 | 失败 | 跳过 | 单次整组耗时 |
|---|---:|---:|---:|---:|---:|
| 第 1 批基线 `2db6428` | 255 | 224 | 30 | 1 | 451.99 s |
| 第 2 批 `bb1e950` | 259 | 230 | 28 | 1 | 411.18 s |

两份 JUnit 按用例 ID 对齐后，224 个原有通过、28 个共同失败及 1 个跳过均保持原状态。其余 2 个旧失败转为通过，新增的 4 个用例全部通过，合计多出 6 个通过。没有移除用例或新增失败。同口径整组重跑复现了此前的总数。

| 测试文件 | 用例 | 第 1 批 → 第 2 批 | 变化原因 |
|---|---|---|---|
| `test_nonuniform_recovery_engine_adapter.py` | `test_adapter_planner_path_derives_schema_and_decides` | 失败 → 通过 | 测试注入固定 48 GiB HBM，CPU 上可以真正执行参数采集和决策断言。 |
| `test_nonuniform_recovery_engine_adapter.py` | `test_adapter_planner_path_refuses_modelless_schema_derivation` | 失败 → 通过 | 相同的 HBM 隔离使测试可以执行缺少模型时的异常断言。 |
| `test_nonuniform_recovery_engine_adapter.py` | `test_only_coordinator_searches_and_broadcasts_errors` | 新增 → 通过 | 检查只有协调者搜索，其他 rank 收到相同结果或错误。 |
| `test_nonuniform_recovery_engine_adapter.py` | `test_planner_schema_uses_global_decoder_layer_ids_on_every_stage` | 新增 → 通过 | 非首个 PP 段采集参数时使用全局 decoder 层号。 |
| `test_recovery_calibration_adapter.py` | `test_planner_applies_tp_link_recovery_and_hazard_inputs` | 新增 → 通过 | 校验分 TP 端点代价、链路和恢复输入，以及 MTTI 确实进入模型。 |
| `test_recovery_calibration_adapter.py` | `test_size_specific_recovery_costs_do_not_leak_between_scales` | 新增 → 通过 | 检查建连和恢复步的实测代价按对应规模查表。 |

两个旧用例在第 1 批都因本机 CPU 版 PyTorch 无法读取 CUDA HBM 而提前退出。控制实验保留 2db6428 的生产代码和原始测试函数，只给测试进程提供相同的 48 GiB 容量，两例均通过。这两项变化的原因是隔离了测试的 GPU 硬件依赖。全局层号的生产修正则由表中新增的专门用例覆盖。

### 后续版本的复现命令

下面的 PowerShell 命令在相同 Python 环境下对两份指定检出串行运行。先将 `$Baseline`、`$Candidate`、`$Deps`、`$Out` 分别设为两个绝对检出路径、同一份外部依赖目录和保存结果的目录。复测相同协议时固定下面的十个模块，模块内新增的用例独立列出。若修改模块集合，在两个版本上重新建立同范围基线。

```powershell
$PythonExe = (Get-Command python).Source
$env:PYTHONUTF8 = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$names = @('nonuniform_parallel', 'nonuniform_parallel_grad_exchange',
  'nonuniform_parallel_migration', 'nonuniform_parallel_profiling',
  'nonuniform_parallel_recovery', 'nonuniform_parallel_recovery_split',
  'nonuniform_parallel_seq_par', 'nonuniform_recovery_engine_adapter',
  'recovery_calibration_adapter', 'recovery_transfer_waves')
$files = $names | ForEach-Object { "tests/unit_tests/nonuniform/test_$_.py" }
foreach ($version in 'baseline','candidate') {
  $tree = if ($version -eq 'baseline') { $Baseline } else { $Candidate }
  $env:PYTHONPATH = $Deps, (Join-Path $tree 'Megatron-LM'), $tree -join [IO.Path]::PathSeparator
  Push-Location $tree
  try {
    git rev-parse HEAD
    & $PythonExe -u -m pytest --noconftest -q --tb=line -o junit_family=xunit1 `
      "--junitxml=$Out/$version.xml" @files
    if ($LASTEXITCODE -notin 0,1) { throw "pytest exit $LASTEXITCODE" }
  } finally { Pop-Location }
}
& $PythonExe ./scripts/compare_nonuniform_junit.py "$Out/baseline.xml" "$Out/candidate.xml"
```

比较脚本位于本次补充提交的 `scripts/`。执行最后一行时从该检出根目录调用脚本。

# 8b 校准与建库

在与正式评测相同的 HCU 容器和 DTK 环境里执行。需要可由 `srun` 启动的两台空闲节点，每台 8 卡，所有节点可见同一份代码、分词器、数据集和输出目录。按主 runbook 用 `check_idle.py` 核实节点，并确认输出盘至少有 200 GB 空间。脚本会用 `experiments/e2e_eval/config.py` 的 8b 训练参数和环境启动，记录每个布局的实际 argv 和硬件指纹。模型为 36 层、隐藏维 4096、32 个查询头、8 个 KV 组、head dim 128、padding 后词表 152064、序列 2048、microbatch size 1。

## 采集

以下命令在分配到的节点、容器内、仓库根目录执行。`HBM_GIB` 填每卡可供训练使用的实测预算。60 GiB 是单机 CPU 检查过的示例输入。输出放在全新的共享目录。通过 `srun` 可用的 Python 环境须包含 PyTorch、NumPy、SciPy 和项目训练依赖。

```bash
set -euo pipefail
exec </dev/null
export LAUNCH_BACKEND=torchrun TORCH_COMPILE_DISABLE=1
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CAL_RUNS="$RUNS/soft-8b-e1-$(date +%Y%m%d-%H%M%S)"
export HBM_GIB=60
export E1_ITERS=10 E1_REPEATS=3
bash scripts/offline_profile.sh
```

一、二节点网格分别采集 TP1 起和 TP2 起的布局，补齐 TP8 的首、中、末段。两者都使用 `generate_e1_grid_layouts`，按该副本分配的 microbatch 数、各段 1F1B 在途激活、logits 和参数状态过滤显存，TP 组限于节点内部。每个 worker 采用 `--recovery-calibration-mode build --padded-vocab-size 152064`。拟合读取每个重复的原生 train.log，校验 tokenizer 初始化后解析出的模型及硬件指纹，建库再次核对 8b 的目标指纹。`grid/` 保存布局，`raw/<layout>/r*/` 保存每个 rank 的 profile、训练日志和启动上下文。中断后在同一作业环境续跑时仅跳过有 `done` 标记的重复。

`e1_fit.json` 分别从前向、反向的 `stage_service` 微秒数拟合每个 TP 的每层斜率、固定截距、首段和末段开销。拟合按层数与角色组合汇总，保留独立布局的服务时间误差。`timer_diff.json` 逐次核对 holdout 的 step wall 与使用实测各段服务时间、1F1B 调度和链路延迟的计算时间。其差值包含未模拟的同步和优化器等开销，未将可能重叠的窗口直接相加。网格只使用 PP≥2 的副本，以保证 P2P 调度可以记录服务时间。

`probes/p2p_bw.json` 保存每个有向 rank 对的空闲吞吐和小消息延迟、各节点内和节点间的争用样本。`GiB/s × 2³⁰` 换算为 bytes/s。现有 `probe_pg_cost.py` 输出每轮、每个成员的毫秒，建库取每轮成员最大值后对三轮取中位数，分别保留 2、4、8 人组的建组代价。这些值衡量 `new_group` 调用。world 探针单独测初始化至首个 collective 完成，每个 world 尺寸单独入库。

## 按规模补录恢复项

32 / 64 卡各丢一张卡后的 world 分别有 31 / 63 人。若已分配 4 / 8 个八卡节点，可用下面的纯 world 探针补入对应样本。脚本用每个节点一个 task 派生本地进程，最后一台少启一张卡；按实际 rank 数初始化，与常规 torchrun 入口使用同一 HCU 通信环境。若该项尚无实测，在该档保留缺数。

```bash
mapfile -t run_env < <(python -c 'from experiments.e2e_eval.config import ENV; print(*[f"{k}={v}" for k, v in ENV.items()], sep="\n")')
export "${run_env[@]}"
export PROBE_NODES=4  # 64 卡实验改为 8
export PROBE_OUT="$CAL_RUNS/probes/world-$((8 * PROBE_NODES - 1)).json"
srun --nodes="$PROBE_NODES" --ntasks="$PROBE_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | sed -n "1p")
  export MASTER_PORT=29641 WORLD_SIZE=$((8 * PROBE_NODES - 1))
  n=8
  if (( SLURM_PROCID + 1 == PROBE_NODES )); then n=7; fi
  pids=()
  for ((i=0; i<n; i++)); do
    LOCAL_RANK=$i RANK=$((8 * SLURM_PROCID + i)) \
      python multi/check_nodes/probe_p2p_bw.py --world-only --output "$PROBE_OUT" &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  exit "$rc"
' < /dev/null
```

用第 1 批解析器得到的合格 8b 单故障 measurements 可补入按初始规模分开的恢复步。输入须保留相邻的原始 `spec.json`。运行配置要求关闭编译、64 MiB 异步传输。以下示例在上述两档 world 与恢复步文件都已到齐时执行。缺少的可选输入直接省略。

```bash
SKIP_E1=1 SKIP_P2P=1 bash scripts/offline_profile.sh \
    --world-probe-json "$CAL_RUNS/probes/world-31.json" \
    --world-probe-json "$CAL_RUNS/probes/world-63.json" \
    --recovery-measurement "$T1_32/measurements/measurements.json" \
    --recovery-measurement "$T1_64/measurements/measurements.json"
```

产物位于 `experiments/e2e_eval/calibration/calibration_<model>_<hw>.json`。指纹含编译开关，正式启动使用 `require`。核对 `compute` 的 TP1/2/4/8 四组参数、`comm` 的机内及跨节点值、`recovery` 的实际规模、`sources` 与未模拟残差后，按文件名提交实测库。独立布局的服务时间误差与 Q、R 和显存误差是不同指标。Q、R 与显存精度需用正式故障运行验收。恢复时的旧状态驻留比例尚无实测，默认取 0；第 3 批采集前保留待测。本次本地工作仅验证程序、夹具及布局覆盖，实测库由集群采集生成。

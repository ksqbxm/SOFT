# Wave 122 单机 8 卡复现

脚本：`multi/check_nodes/probe_recovery_wave122.py`。只依赖容器现有的 Python、PyTorch 和标准库，
不导入 Megatron，不修改生产恢复代码，也不读取 `NU_RECOVERY_WAVE_MB` 或 `NU_RECOVERY_SYNC_WAVES`。

## 依据与实验边界

`run64_single_r13_e118075_try2.log` 的所提供片段显示：Wave 121 的 15 个成员全部对齐；
Wave 122 全部返回提交，只有逻辑 rank 1 缺少 `WAVE_DONE`，对应 `SeqNum=125` 超时。
rank 4→1 的 9 条操作在顺序、dtype、元素数和分片坐标上匹配。这定位了未完成的波，
但还不能证明“35 条操作”或某个字节数是唯一原因。

用户于 2026-12-10 提供了以下 DCU 实测汇总，环境为 PyTorch 2.13 / DTK 26.10 / RCCL 2.27.7。

单机 8 卡探针使用 `3712cb9`，共 **6/6 通过**，每次均为 `exit=0`、`8/8 RUN_PASS`：

| 用例 | 独立运行结果 |
| --- | --- |
| `baseline_1`、`baseline_2`、`baseline_3` | 3/3 通过 |
| `repeated_122`，连续回放 100 次 | 1/1 通过 |
| `with_121`，Wave 121→122 | 1/1 通过 |
| 补齐 `CUDA_DEVICE_MAX_CONNECTIONS=1` 和完整 `run_node.sh` 环境后的 Wave 121→122 | 1/1 通过 |

64 卡训练使用零改代码的 `e118075`，均为 `NU_RECOVERY_SYNC_WAVES=0`：

| `NU_RECOVERY_WAVE_MB` | 场景 | 端到端结果 |
| --- | --- | --- |
| 256（原默认值） | 原失败配置 | 0/4 通过，均卡在 rank 1、SeqNum=125 |
| 64 | `fault_single_r13.yaml` | 连续 3/3 完成 iteration 8/8；15/15 damaged_state_ready |
| 64 | `fault_node1_r8_15.yaml` | 1/1 完成 iteration 8/8；8/8 damaged_state_ready |

64 MiB 合计 **4/4 端到端通过**。单 rank 故障的 bytes_moved=79.68 GB，
三次 loss 分别为 9.4754、9.4755、9.4755，稳态 1.75–1.77 s/iter；
整节点故障的 bytes_moved=81.66 GB，loss=9.4701，稳态 1.41 s/iter。

已观察到的死锁发生在多机重建通信组场景，单机原样回放未复现。
改变波次大小同时改变操作数量、组合及跨波提交，尚未单独确定底层触发阈值。
本轮据此将已验证的 **64 MiB 异步配置**设为默认，不引入新的调度逻辑。

Wave 122 的单向消息清单按以下顺序生成，然后各 rank 保留自己的端点，绝不按 peer 重新排序：

1. 四条 FP32、12 MiB QKV `exp_avg_sq`：5→3、6→4、6→5、7→6。
2. rank 4 发给 0、1、2、3 的小 tensor。先 layer 12 的 q_layernorm（128 元素），
   再 layer 13 的 input_layernorm（4096 元素）；各自依次发送 master、model、exp_avg、exp_avg_sq，
   每种状态先完成四个目标的枚举，再进入下一种。model 为 BF16，其余为 FP32。
3. 四条 FP32、48 MiB FC1 master：4→0、4→1、5→2、5→3。

总计 40 条消息、251,894,784 字节（240.2255859375 MiB），各 rank 端点数为
`[9, 9, 9, 10, 35, 4, 3, 1]`。rank 4 的 35 条操作是 1 条接收、32 条小 tensor 发送、2 条大 tensor 发送。
rank 6 的新日志在第三条操作处截断，7→6 接收由 rank 7 的完整发送记录和此前 dc6d0f1 的顺序还原。

`wave121-122` 还原实际 Wave 121 的 24 条消息后再回放 122；不是用无关通信凑 SeqNum。
小 tensor 的多 peer 发送复用源缓冲区，分片大 tensor 使用独立 payload；源与目标缓冲区分离。
数据是可校验的合成模式，不是原模型权重。所有缓冲区和校验参考在 P2P 前分配。

本脚本新建的是 **8-rank 通信组**，原运行是重建后的 **63-rank recovery group**。
预连接只覆盖这两波涉及的 peer，未重放全部历史连接、旧组销毁、训练计算、完整目标张量布局或 Wave 0–120。
因此单机通过不能否定历史操作、地址布局或通信组生命周期的影响；SeqNum 也不要求与原日志相同。

## 单节点 Slurm / Docker 命令

在登录节点执行。使用原故障运行的 Node 0、同一容器、相同 DCU 可见顺序和实际生效环境。
执行时这八张卡应空闲，避免其他训练或探针干扰通信结果。
将下列路径和分配编号替换为当前值。`ENV_SETUP` 是原 64 卡任务实际 source 的环境脚本，
**不要未经核对改成仓库的 `requirements/env.sh`**。若原命令还有 `--env-file`、`-e`、
其他挂载或 RDMA 设备选项，也原样保留。所有 `PROBE_*` 变量仅控制本探针。

```bash
JOB_ID=你的当前分配编号
NODE=原运行的Node0节点名
REPO=/public/home/qianyj1/harry/lxh/SOFT
ENV_SETUP=/原64卡任务使用的环境脚本绝对路径.sh
OUT_BASE=/public/home/qianyj1/harry/lxh/run64/wave122_$(date +%Y%m%d_%H%M%S)
IMAGE=42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146

run_probe() {
    local case_name=$1 repeats=$2 run_name=$3 timeout_seconds=${4:-60}
    local out="$OUT_BASE/$run_name"
    mkdir -p "$out"
    local rc=0
    srun --jobid="$JOB_ID" --overlap -w "$NODE" -N 1 -n 1 \
      docker run --rm --init --network=host --ipc=host \
      --device=/dev/kfd --device=/dev/dri \
      -v /opt/hyhal:/opt/hyhal:ro \
      -v "$REPO:$REPO:ro" -v "$ENV_SETUP:$ENV_SETUP:ro" \
      -v "$out:/probe-logs" -w "$REPO" \
      -e PROBE_ENV_SETUP="$ENV_SETUP" -e PROBE_CASE="$case_name" \
      -e PROBE_REPEAT="$repeats" -e PROBE_TIMEOUT="$timeout_seconds" \
      "$IMAGE" bash -lc '
        set -e
        source "$PROBE_ENV_SETUP"
        export LAUNCH_BACKEND=torchrun
        exec timeout --signal=TERM --kill-after=10s "$((PROBE_TIMEOUT + 60))s" \
          python3 -m torch.distributed.run \
          --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
          --log-dir /probe-logs/torchrun --redirects 3 \
          multi/check_nodes/probe_recovery_wave122.py \
          --case "$PROBE_CASE" --repeat "$PROBE_REPEAT" \
          --timeout-seconds "$PROBE_TIMEOUT" --log-dir /probe-logs/events
      ' >"$out/launcher.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/exit_code.txt"
    printf 'case=%s repeat=%s exit=%s logs=%s\n' "$case_name" "$repeats" "$rc" "$out"
    return "$rc"
}

# 三个独立进程组 / 容器，失败后也不会复用损坏的 communicator。
for trial in 1 2 3; do
    run_probe wave122 1 "baseline_$trial" || true
done
```

默认进程组和 Store 超时均为 **60 秒**，外层 `timeout` 在 **120 秒**发送 TERM，
再过 10 秒仍未退出则 KILL。它包围整个 torchrun 进程组，不使用 `--foreground`，
容器的 `--init` 负责回收子进程。若内部超时改为 600，外层自动变为 660 秒：

```bash
run_probe wave122 1 baseline_long 600
```

超时退出、初始化失败、OOM、数据不匹配均不算“复现同一种死锁”。应先看失败阶段和首个异常。
`timeout` 导致的退出通常是 124 或 137；以实际日志为准。不要只看 launcher 的退出码。

只有前三次原样单波都通过时，继续以下两个独立运行：

```bash
run_probe wave122 100 repeated_122 || true
run_probe wave121-122 1 with_121 || true
```

每次调用使用新的 `run_name`。脚本以排他方式创建 rank 日志，拒绝覆盖已有记录。
若执行成功，八个 `events/rank*.jsonl` 都应出现 `RUN_PASS`，torchrun 退出码为 0。

## 日志判读与收集

收集整个用例目录，包括 `events/`、`torchrun/` 下所有 worker 的 stdout/stderr、
`launcher.log` 和 `exit_code.txt`。JSONL 每条写入立即 flush，事件包含 rank、phase、wave、
iteration、墙钟和单调时钟时间；`MANIFEST` 与 `WAVE_START` 包含完整端点元数据。
`INIT_START` 保存环境和 PyTorch/HIP/git 版本，`INIT_DONE` 保存设备信息与 NCCL/RCCL 版本。
每隔“内部超时 + 5 秒”还会向 worker stderr 输出 Python 线程堆栈，直到进程结束。

| 最后事件 | 需要检查的位置 |
| --- | --- |
| INIT_START / PRECONNECT_START | 初始化或预连接；还未进入目标波 |
| BATCH_START，无 BATCH_SUBMITTED | batch 调用尚未返回 |
| WORK_WAIT_START，无 WORK_WAIT_DONE | 对应 Work 的 wait 尚未返回 |
| DEVICE_WAIT_START，无 DEVICE_WAIT_DONE | 设备同步尚未返回；结合 Watchdog 判断 |
| WAVE_DONE 后的 STORE_WAIT_START | 当前波其他成员或 Store 尚未完成 |
| VERIFY_START，无 VERIFY_DONE | 数据校验失败或校验未结束 |
| TEARDOWN_START，无 RUN_PASS | 数据已验证，卡在进程组清理 |

所有 rank 完成设备同步并经 Store 对齐后才启动数据校验；所有校验完成后才允许下一波。
每次重复前将接收缓冲区重新填为 NaN，避免前一次成功掩盖漏写。空批次也执行设备同步和 Store 对齐。
Work 返回与设备完成分别记录，不能只凭缺少 `WAVE_DONE` 断言 batch 内部死锁。

## 最小收口改动

恢复传输器的 `NU_RECOVERY_WAVE_MB` 默认值由 256 改为 **64**，仍允许环境变量覆盖。
`NU_RECOVERY_SYNC_WAVES` 默认值保持 **0**；现有预连接、chunk 大小、op 数量限制、配对、
波次切分算法、异步提交和同步诊断路径全部保留，不改为串行 1-to-1。

未设置这两个环境变量时，现在等价于实测通过的 `NU_RECOVERY_WAVE_MB=64`、
`NU_RECOVERY_SYNC_WAVES=0`。启动脚本若显式设置了 256，仍会覆盖新默认值，需移除该设置或改为 64。
本次不增加扫描框架或未经 64 卡验证的新逻辑，探针继续保留用于独立诊断。

## 本地验证

```bash
python -X utf8 -m pytest -q -o addopts='' tests/unit_tests/recovery_semantics
uv run isort --check-only multi/check_nodes/probe_recovery_wave122.py tests/unit_tests/recovery_semantics/test_wave122_probe.py
git diff --check
```

CPU 测试保存从日志独立提取的 16 份端点清单摘要，验证字段与顺序；以小 tensor 模拟八个参与者，
进行实际 CPU 数据拷贝及真实 FileStore 对齐，覆盖两波、重复回放、延迟成员、共享源缓冲区、BF16、
超时与失败停止。这些测试不模拟 RCCL 通道、硬件完成事件或吞吐，不替代 DCU 运行。

`3712cb9` 提交时的本地结果：恢复语义套件 **102 项通过**（新增探针测试 37 项）；16 份逐 rank 清单
与所提供日志的字段、顺序对照一致。isort 检查、Python 语法检查和文档 Bash 语法检查通过；
用独立 sleep 子进程验证外层 timeout 返回 124 并终止子进程组。Windows 沙箱最初阻止 Git Bash
初始化，同一测试在获准的沙箱外环境中通过。Black、Ruff 本机未安装，未执行这两项检查。
本机是 PyTorch CPU 环境，未运行 DCU/RCCL 实验，也尚未确认任何硬件触发阈值。

本轮默认值收口的本地验证：**114 项通过**，包含上述 102 项回归及 12 项波次测试。
波次测试隔离 GPU 包引导后运行原测试函数和实际生产定义，覆盖默认 64 MiB、默认异步、
环境变量显式覆盖为 64/256 MiB、配对与完成顺序；不是新增的 DCU 实测。
生产文件与 `e118075` 逐字对照，仅默认常量及其文档字符串发生变化；isort、语法和 diff 检查通过。

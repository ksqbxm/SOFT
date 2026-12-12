# C5 步内、步后与 B7 显存诊断

[运行配置](soft_eval_v2_runbook.md)的 SOFT smoke 命令使用 `--diagnostic --recovery-calibration-mode build`。本轮给每个 worker 的事件流增加 `recovery_diagnostic_span`。按 attempt、逻辑 rank、iteration 和 clock_id 对齐。setup 事件沿用故障时已完成的 iteration，详细区间使用将要提交的 iteration。历史 T1 分别为 2 和 3，smoke 单故障默认为 3 和 4。

| 在同一张卡上核对的窗口 | 诊断证据 |
|---|---|
| training_groups_end → 首次 launch | `prepare_transfer_inclusive` 包含 schema 汇集、计划、分配、`coverage`、`report`、`preconnect`。只在外层区间内扣除内层区间并集，单列其余时间。按同一解析器再次运行后比较，分别报告供体和受损副本。|
| step_start → step_end | 在正常步和恢复步返回时显式完成设备工作，记录 `device_tail_before_step_end`。这次等待纳入诊断步体。实际生产 wall 用无诊断运行，列出同步对调度的影响。|
| step_end → commit | 两种恢复角色都会进入数据路径恢复函数，记录 `restore_data_path` 实际持续时间，同时记录 `training_log`。这些区间以外的等待继续单列。检查各 rank 的步后时间和稳态相同边界。|
| 第一次集合通信 | 在生成独立诊断 manifest 前设 `NU_RECOVERY_KINETO=1`，收集每个幸存 rank 从故障到恢复提交、以及 5–7 步的 CPU 与设备 Chrome trace，位于 `attempts/0/profiles`。按 c10d 组名、成员、collective 序号、dtype/bytes、线程、设备流和关联 ID 定位首次操作及完成点。导出在提交之后，会扰动下一步的提交间隔；这一轮仅用于诊断。|

### RCCL 原生初始化

在有 bpftrace 权限的 Linux 节点、worker 所在的 PID 和单调时钟命名空间，用本次 RCCL 二进制的符号表及对应源码选定真实执行的初始化/首次建连函数。先在每个节点启动下面的采集器，再运行训练。传入精确的 ELF 符号名，含 C++ 修饰名。每节点写各自文件，保存镜像、库的 build ID 和 bpftrace stderr。采集结束后用 Ctrl-C 停止。采集器按 PID 输出 API 进入/退出、线程和可用的 communicator 指针，也记录给定原生函数的进入/退出。

```bash
bash scripts/probe_rccl_first_collective.sh "$RCCL_SO" "$INIT_SYMBOL" "$CONNECT_SYMBOL" > "$RUNS/rccl-$(hostname).log"
python scripts/summarize_rccl_first.py "$ATTEMPT/events/rank-0.jsonl" "$RUNS/rccl-$RANK0_HOST.log"
```

先核实同一主机、单调时钟、PID 及探针覆盖范围；需要支持 nsecs(monotonic) 的 bpftrace。在容器内采集时使用容器 PID，在宿主采集则需要显式对应 PID。批量提交在 ncclGroupEnd 内触发时，按同线程 groupStart 至 groupEnd 之间的实际调用核对成员及指针。解析器区分 communicator 创建代次、成功初始化后的首次调用和同 op、dtype、count 的后续调用，列出 public init 以及 ncclGroupEnd 对应的队列。多操作组保留候选，跨线程或缺失创建记录时保持未知。计入主机耗时的区间按同线程调用关系裁剪到步窗口并取并集。它是实测的主机耗时。异步辅助线程初始化需由同一 communicator 的依赖关系和设备 trace 进一步归属。指针会跨 epoch 重用，不能仅按裸地址合并。尚未直接观察到的初始化时间留空。只有能证明实际阻塞的部分才进入步内关键路径，将普通传输、计算、对端等待、CPU 工作和未归因部分分列。构建含符号的诊断 RCCL 或在相应入口/返回记录 commId 后重测，可补齐剥离符号、丢事件或跨线程关联不足的运行。初次减暖调用耗时只作旁证。

若步后延迟来自留证据，将相关工作移到真实提交以后，并用相同提交语义复测；若来自数据加载器，复用或提前构建时需核验恢复步和下一步的样本 ID 与 offset；若来自 GPU，按设备完成点计回恢复步。历史 wall 保留原始边界。当前日志尚不足以选择上述哪项生产优化。

### 按实际布局验收显存

B7 单独启动 32 卡、8b、单故障诊断，使用新输出目录。在生成 manifest 前导出 `NU_B7_REPLAY_RANK13=1`，沿用 smoke 生成与启动命令。该开关只接受上述诊断 spec，固定 [第 2 批选中的物理布局](../experiments/e2e_eval/b7_rank13_layout.json)，通过协调者和正常恢复执行器下发，输出 `diagnostic_layout_pin`。该运行只验显存。单独的 planner 作业用于比较候选。保持 36 层、旧布局 10/10/10/6、序列长度 2048、GBS 32、受损/健康副本稳态 15/17。

在独立输出目录中生成并执行。将下面两个 Slurm 参数替换为已分配的 4 个节点和作业号。关闭 Kineto 以免记录张量形状延长其生命周期。

```bash
cli=experiments/e2e_eval/eval.py
NU_B7_REPLAY_RANK13=1 NU_RECOVERY_KINETO=0 python "$cli" generate \
  --mode smoke --world-size 32 --model 8b --case single_gpu --repeats 1 \
  --diagnostic --recovery-calibration-mode build --output-dir "$RUNS/b7-fixed32"
python "$cli" run --manifest "$RUNS/b7-fixed32/manifest.json" --case single_gpu \
  --jobid "$SLURM_JOB_ID" --nodelist "$SLURM_JOB_NODELIST"
```

校验第 0 段 ranks 0/1、末段 rank 15 以及健康副本全部 ranks。逐卡提取 `recovery_memory_rank` 的 before_fault、after_commit 和 first_ordinary_step。后者覆盖与历史全局峰同一截至首个普通步的窗口（历史 T1 为第 4 步）。解析结果的 `recovery_memory_by_rank` 保留角色、物理成员、TP、层范围、allocated、reserved、peak、参数、FP32 主权重、两份 Adam 动量及梯度。payload 按局部张量大小统计；旧独占 storage 按整块缓冲区实际字节去重，使用弱引用，剔除仍被新布局主动使用的 storage。此项只覆盖上述可追踪状态。分配器保留的空闲缓存另计。真正驻留的旧状态以提交后仍存活且脱离新状态的旧 storage 为证，历史表中此项留空。

`NU_PREALLOC_VRAM_GB=36` 的启动代码按 4 GiB 块尝试预热再释放，36 对应 38,654,705,664 字节。硬件并没有因此获得分配上限。本轮 planner 在设置该值时以此 GiB 预算和原硬件安全预算的较小者作容量过滤。B7 分别报告峰值与 36 GiB 的差、每卡物理容量和 allocator reserved；预热可能失败或缓存重用，不能从启动参数推导实测峰值。

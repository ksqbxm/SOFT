# C5 恢复首步对账与 C3 集群探针

## C5 要解释的时间

用第 1 批解析口径重放 `t1_soft32_64_raw.tar.gz`。每条运行读取 `attempts/0/events/rank-0.jsonl` 和同 rank 的原生日志。恢复步取第 3 步，稳态窗口为第 5、6、7 步。下表各行单位为秒。两种稳态口径分别用于复现投影表、比较相同代码边界。

| 同一幸存 rank 0 的指标 | 32 卡 | 64 卡 |
|---|---:|---:|
| 第 3 步 step_start → step_end | 5.963480 | 5.847248 |
| 5–7 步稳态提交间隔，评测表口径 | 3.450140 | 3.639203 |
| 上两行之差 | 2.513340 | 2.208046 |
| 5–7 步 step_start → step_end 均值 | 3.446427 | 3.635664 |
| **C5 步内分项要对齐的差额** | **2.517053** | **2.211584** |
| 第 3 步 step_end → commit，单独计入恢复 wall | 2.822280 | 3.564144 |

32 卡的 rank 0 属于受损副本。第 3 步其提交记录计入 0 个本地样本，健康副本的样本记录 rank 16 计入 32 个，第 5 步两者各计 16 个。rank 16 的第 3 步体耗时 8.081188 s。其本机时间轴上，进入健康副本前向和进入梯度同步分别距 step_start 约 0.004 和 6.911 s。各 rank 进入恢复步的时刻不同。C5 需同时采集供体、接收方及其通信对端，再回到计时 rank 的等待区间核对差额。

32 卡 rank 0 的原生日志在 `damaged_state_ready` 与 `recovery_step_done` 之间记录了 56 条 RCCL Channel 消息。前一个标记早于 step_start 约 23 ms。这些行提供了连接活动的线索，缺少能对齐到步内时钟的起止时间及阻塞记录。历史数据无法给出懒初始化占 2.517053 s 中的多少。

逐个检查幸存 rank，在各自的 `damaged_state_ready` 或 `healthy_forward_started` 至 `recovery_step_done` 之间，32 卡的 31 个、64 卡的 63 个幸存 rank 都没有 `NCCL INFO Init timings -` 汇总行。从各 rank 的 `fault_detected` 到上述角色起点则分别有 296 / 602 行。这些是每 rank 的日志条数，同一个组可在多个 rank 打印。这组角色边界与解析器的 step 边界也略有差异。

## 第 3 批 C5 验收口径

1. **同窗复算。** 在同配置诊断作业中，对恢复步与 5–7 步记录同一逻辑 rank 的单调时钟、epoch、iteration、角色、实际 microbatch 数、提交样本数及 step 边界。报告故障前后的布局。同步采集健康副本承担额外 microbatch 的计算、受损副本的梯度参与和等待，以及两者常规稳态下的对应耗时。新运行对齐自身实测差额。T1 的 2.517053 s 用作历史参照。
2. **识别首次。** 在建组时给每一代 world、TP、DP、梯度或其他训练组关联 namespace、逻辑成员、重排后的后端 rank 和组标识，标注新建、复用或预热。对每组记录实际第一次集合通信的 op、数据类型、字节数、流、调用序号、host 进入/返回与设备完成点。覆盖 C++ reducer 和融合调用路径。若预热或建组本身已经触发初始化，耗时归入对应阶段。另记第一次训练 collective。
3. **拆出懒初始化。** 用相同 rank、线程/流、设备及 communicator 标识关联 RCCL 初始化、bootstrap、首次连接等原生区间。若使用独立 profiler 时钟，记录时钟对应关系。给出第一次集合通信的完成延迟，其中阻塞该次调用的初始化/连接时间、普通传输和可独立识别的对端等待。初始化字段带来源与覆盖情况。若目标镜像只打印整次 init 汇总，诊断构建需在实际 communicator 初始化及首次 transport 建连的入口/出口发同钟事件，记录 PID、线程、commId、rank 及操作序号。在首次训练调用进入前已完成的工作归入建组。覆盖完整且确证无步内初始化才可填 0。另列同组同 op、大小和 dtype 的暖调用中位值及首次减暖值，作为交叉检查。若后端只有整次调用计时，直接初始化字段留空，C5 的直接归因项标为待测。异步 Work 返回、日志行数或首次减暖值均不足以填写该字段。
4. **核对关键路径。** 用本 rank 计时窗口内的时间区间并集，按实际阻塞关系分出有用计算、首次初始化阻塞、暖通信/等待、可识别的主机工作及未归因。显式标记通信和计算重叠。多 rank 的秒数各自保留。只把实际阻塞观察 rank 的等待计入其 wall 一次。分别核对恢复步和各稳态步，再作差。未舍入的各分项差与未归因差之和须在记录精度内对齐实测步内差额，同时报告残差和误差来源。仅由残差补齐账面仍不足以认定原因。
5. **分开步后工作。** 将 step_end 到 commit 的报告生成、覆盖检查、同步与剩余时间另列。记录 preconnect、world/训练组预热的归属，以免一段延迟既出现在建组表又出现在步内表。详细计时只在诊断运行启用，保存采集开关，报告同步计时和常规运行的差异。

## 运行通信器复用和延后 abort 探针

在与训练一致的 HCU/RCCL 容器和代码树内执行，先按主 runbook 确认节点空闲。输出目录须为各节点共享路径。默认是两台八卡节点、单个 torchrun、逻辑 rank 13 退出。旧 world 的 0 和末位 rank 构成一个成员保持不变、后端 rank 会改变的组。另一个含故障 rank 的旧组需要释放，并创建新成员组。四种模式各用新的作业步骤和输出目录。示例在已获分配的节点内执行：

```bash
export PROBE_NODES=2 PROBE_DEADLINE_S=240
bash scripts/probe_recovery_groups.sh "$RUNS/probe-control" control
bash scripts/probe_recovery_groups.sh "$RUNS/probe-reuse" reuse
bash scripts/probe_recovery_groups.sh "$RUNS/probe-defer" defer-abort
bash scripts/probe_recovery_groups.sh "$RUNS/probe-both" both
```

| 模式 | 成员未变的组 | 废弃旧组的 abort |
|---|---|---|
| control（默认） | 重建 | 创建目标子组前 |
| reuse | 保留原通信器，按新 world rank 重新注册 | 创建目标子组前 |
| defer-abort | 重建 | 模拟恢复提交后 |
| both | 保留原通信器，按新 world rank 重新注册 | 模拟恢复提交后 |

先核对 control，再分别运行两个单项，单项都通过再跑 both。用 32 / 64 卡复核时，分别在相应分配内设 `PROBE_NODES=4` / `8`，每个模式使用新的输出位置。超时、进程崩溃、映射或数值不符以及缺少任一幸存者记录都不能判为通过。回传每个模式的 `worker.log`、各 rank JSON 和汇总 `result.json`。超时或提前退出时保留已写的证据及退出码。

探针同时检查 world 缩容、成员映射变化后的广播源、同一通信器句柄和集合运算数值、abort 相对于模拟提交的顺序、abort 后的通信以及退出。每次建组、重新注册和首次采样的边界见 `worker.log` 中的 `group_probe_span`。首次集合通信耗时见 rank JSON 的 `first_span` 和 `first_s`，后续五次的中位值为 `warm_median_s`。结合 host、PID、逻辑 rank 和组标识检查 RCCL 日志。首样本的同进程单调时间差包括设备完成等待。日志标记写在计时区间外。该结果用于评估开关兼容性。训练中 2.5 s 的归因仍需上面的真实路径打点。本轮交付探针与验收口径。两个生产开关在第 3 批实现并默认关闭，集群探针结果待回传。

# 第 3 批通信组与传输

## 32 卡 T1 实际初始化的组

读取每张卡原生日志中幸存 WORLD 的首次 `Init COMPLETE` 以及 `fault_detected` 后到恢复就绪的所有 `Init COMPLETE`。按 RCCL 的 commId 跨 rank 合并成员，再与代码的建组顺序和进程组用途对齐。下表为受损副本 rank 8 的 14 个通信器，含 1 个 WORLD 和 13 个子组。rank 0 有 13 个，健康副本的 rank 24 也有 14 个。T1 的受损副本各段 TP 为 8/4/2/1，启动参数 `sequence_parallel=False`。这些运行的布局与第 2 批合成夹具结果不同。

| 顺序 | commId | 逻辑成员 | 用途 |
|---:|---|---|---|
| 1 | 3246dec23446b538 | 全部 31 个幸存者 | 缩容 WORLD，后端全员协调、旧路径的 schema 收集 |
| 2 | d9aaad0672394566 | 全部 31 个幸存者 | 独立 active 组，迁移 P2P、恢复 barrier、后续全员归约 |
| 3 | ebb4f90e6680a0f7 | 8,9,10,11 | 当前流水段 TP 计算及组内广播 |
| 4 | 3918b784133be6d7 | 8 | singleton，CP、Megatron DP/专家兼容接口 |
| 5 | 6f60058cff6d0a1e | 0–12,14,15 | 副本 MP，重建优化器时参数组对齐 |
| 6 | dbf3da23079f4188 | 0,8,12,15 | 副本流水段 leaders，样本/损失相关同步 |
| 7 | fad8c20ebb468726 | 8,24 | 该层区间跨副本梯度对齐 |
| 8 | f2a2228e54979a5f | 8,28 | 另一层区间跨副本梯度对齐 |
| 9 | 947a6c413d12d8d4 | 8,9,10,11 | 梯度重分片前阶段的专用 TP 组 |
| 10 | 7d17b68252b02dab | 8,9,10,11 | 梯度重分片后阶段的专用 TP 组 |
| 11 | 5910aa7f7a016f93 | 0–11 | 入边界的全 TP 组，供 sequence parallel 分片交换使用 |
| 12 | f58328a4bc116c03 | 0,8 | 入边界的 leader P2P，当前模式使用 |
| 13 | 9de2597406dda942 | 8,9,10,11,12,14 | 出边界的全 TP 组，供 sequence parallel 分片交换使用 |
| 14 | 9632a4531e7be8db | 8,12 | 出边界的 leader P2P，当前模式使用 |

`NonuniformParallelP2PCommunicator._p2p_group` 对每个边界根据 `config.sequence_parallel` 选择一种成员集合。rank 8 的第 11、13 项可以在本次非分片配置的子集探针中剔除。若启用 sequence parallel，则应保留全 TP 边界组并剔除与其成员不同的纯 leader 边界组。独立 namespace 的相同成员组承载不同通信顺序，须保留其身份。其余组的未使用判定需要真实训练的首次调用证据。

## 第 3 批恢复路径

- C4 在故障前一代的 TCPStore 上为 epoch 和 iteration 建独立前缀。所有幸存者提交本地参数 schema，协调者合并、搜索并发布结果或失败原因。包括待闲置卡的所有幸存者比对目标摘要后，只为目标活跃集合重建一次 WORLD，并在建组阶段完成首次 barrier。每张卡的 `recovery_decision_timing` 记录 store 决策和 world 建连的两个实际区间。
- C2 将去重的有向迁移边确定性地贪心着色。一个颜色内每张卡最多参加一条边，各端按颜色顺序完成一字节预连接。同色无相交端点且无需全局 barrier。实际传输仍在本卡预连接完成后开始。
- C1 无本地 P2P 或 SELF 拷贝的卡跳过该阶段的设备围栏。涉及本地复制、发送或接收的卡仍在下一次使用设备或通信器前等待后端真正完成，包括后端提交后返回空 Work 列表的情况。只将正常步 microbatch 计划的 CPU 计算移入 donor 传输窗口。
- 报告构建按 semantic ID 索引远端段，覆盖检查按本卡的 semantic ID 索引目标段。C5 的对应耗时须与逐卡迁移、预连接和计时残差分别核对。
- C3 的 `NU_RECOVERY_REUSE_GROUPS=1` 对前后两代 namespace 和逻辑成员相同的缓存组保留句柄、更新后端 rank 映射并重新登记。其余组照常新建。当前生产恢复禁止 `NU_RECOVERY_DEFER_ABORT=1`，默认关闭复用。退役组允许并发 abort，全部 join 成功后主线程逐组 shutdown。幸存者通过独立代次的 Store 确认旧 WORLD 销毁，随后串行重建和预热，单卡组不预热。详见[四仓交接](handoff_gbs1024.md)。复用和延后 abort 的四模式独立故障探针见 [C5 与通信器探针](soft_eval_v2_recovery_probes.md)。

诊断运行在 `recovery_group_identity` 记录同一代 WORLD 和每个本地子组的 namespace、逻辑/后端成员、组内 rank、c10d 组名、创建/复用来源及 host/PID 时钟。用组名匹配 ProcessGroupNCCL 的 PG GUID，再结合相同进程上的原生初始化区间及成员核对 RCCL commId。Python 没有直接暴露的 commId 不填；同一进程并发初始化而原生记录无法区分时，直接归因待测。

## 建组并发与组裁剪的独立探针

使用与训练相同的镜像和拓扑，传入共享路径上的目标 layout JSON。可以从该次训练的 `recovery_search.selected_layout` 或 `recovery_candidate.layout` 提取。示例按 32 卡分配与非 sequence parallel 执行。

```bash
export PROBE_NODES=4 PROBE_SEQUENCE_PARALLEL=0
export PROBE_TARGET_LAYOUT="$RUNS/target-layout.json"
for mode in serial-all parallel-all serial-used parallel-used; do
  bash scripts/probe_recovery_groups.sh "$RUNS/group-init-$mode" "$mode" || break
done
```

每个模式独立启动。未绑定的 WORLD 上按统一顺序创建目标子组对象，然后每卡串行或并发执行各自所有组的首次 all-reduce。并发模式给各个组独立的 host worker、设备流和缓冲区，记录每个组到设备完成的时间，并在预热后再逐组做广播校验。`*-used` 根据这份训练布局和 sequence parallel 开关剔除没有调用路径的边界组。对照使用相同物理 rank 和子组成员。该微基准复现建组阶段，没有执行一次模型训练或一次真实故障。返回四份完整目录，比较幸存卡最大建组 wall、每卡首次调用区间的重叠和有效结果。超时、崩溃、数值不符或任何 rank 证据缺失均不通过。并发及裁剪仅进入探针，生产启用须待该配置的集群验证和恢复训练验收。

# 第 5 批 · 建组关键路径与生产默认值

## 重算阶段 A

输入为 `groups.tar.gz`，SHA-256 `1e65fb7b2a5fc03d9955c6e414ef0696155722acaa55bf067661791d5e6c1fe7`。建组取各目录下逐卡 JSON 的最大 `warm_wall_s`。括号是先在每卡上加 `object_s` 再取最大值，未含独立探针的 store 对齐等待。abort 取所有幸存卡的最大 `abort_with_peer_wait_s`，包括末尾等卡。单位为秒。

| 模式 | 32 卡 | 64 卡 |
|---|---:|---:|
| control 串行 abort | 6.657343 | 6.846494 |
| parallel-abort | 0.813036 | 0.962089 |
| defer-abort，模拟提交后 | 6.956172 | 6.814161 |
| parallel-defer-abort，模拟提交后 | 0.821288 | 1.006971 |
| serial-all | 9.507824（9.558402） | 15.223485（15.277055） |
| serial-used | 7.436625（7.564638） | 12.003265（12.054122） |
| parallel-used | 6.253674（6.306235） | 8.376663（8.426443） |
| parallel-all | 失败 | 失败 |
| topo-reuse，与 serial-all 配对 | 9.537669（9.587850） | 12.590563（12.767712） |

各成功建组模式分别有 32/64 份卡记录，abort 各有 31/63 份，故障卡为 rank 13。topo-dump 只生成和校验拓扑。两种规模的拓扑复用收益不一致，默认不启用。

parallel-all 只留下无建组任务的 rank 13 的 JSON。两份 `parallel-all/worker.log` 都有 `free(): invalid pointer`，torchrun 首个记录的进程退出均为 SIGABRT，32 卡是 rank 12（14:37:13），64 卡是 rank 2（14:51:42）。随后出现通信对端断开、store 连接关闭等错误。日志无法定位错误释放的具体库或调用，不归因为网络故障。该模式保留在隔离探针中，不修复、不投入生产。

## 生产路径

- [核心建组](../Megatron-LM/megatron/core/nonuniform_parallel.py)在初始建组和恢复时使用与 [P2P](../Megatron-LM/megatron/core/nonuniform_parallel_p2p.py) 一致的边界成员。sequence_parallel 关闭时只建相邻段两个 leader 的通信组，内段不再建立两侧全 TP 边界组。打开或未提供模式时保留两套规格并走串行建组，全量对照探针仍可复现。
- 在本卡设备上并发 abort 已分离的旧子组，每个句柄一次。默认等待本卡退出再建组，并保留超时保护。未启用延后 abort 或通信器复用。诊断回退用 `NU_RECOVERY_SERIAL_ABORT=1`。
- 既有正式环境 `NU_DISABLE_SPLIT_GROUP=1` 下，重建 WORLD 后，所有幸存卡按相同顺序注册未绑定设备的子组，先在本代 store 对齐，再并发预热本卡所属的新组。每组独立流做一次 int64 all-reduce，核对逻辑 rank 加一之和，错误直接终止。已复用的句柄不重复预热。初始引导、绑定设备的 split 路径及非 NCCL 后端不做并发预热。诊断回退用 `NU_RECOVERY_SERIAL_WARMUP=1`，保留按需边界。
- 建组探针和 abort 探针是两次隔离实验。parallel-used 同时通过了预热求和和后续广播校验，尚未验证两者合并后的正式故障恢复和新候选的资源峰值。若复测异常，先回退串行预热并保留逐卡日志。SP 开启的布局没有这组性能实测。

## 建组先验和 C1

[R 模型](../Megatron-LM/megatron/core/recovery_decision/rmodel.py)在相同原始卡数、非 SP、无组复用、未整副本退休的重配置中用阶段 A 实测作先验。按需并发组时间至少取这次含建组对象的本卡最大值，保留单组测量给出的下界。并发 abort 单列，延后时只记录递延时间。对其他切分或存在闲置卡的候选，仍使用相同源规模的先验，没有这些候选独立计时。旧全量 abort 组数和生产按需组数不同，采用该先验偏保守。

| 卡数 | T1 首次 WORLD | 并发 abort 含等待 | 对象与并发预热 | 预估合计 |
|---|---:|---:|---:|---:|
| 32 | 1.950 | 0.813 | 6.306 | 9.069 |
| 64 | 2.110 | 0.962 | 8.426 | 11.498 |

运行时的全员 active 子组是原先“第二次 WORLD”，已包含在预热中。首次 WORLD 单独计一次。预估没有覆盖规划、打点、额外对齐及调度波动。需用新版本同一目标布局对照 C5 重新验收，不能把这张表作为恢复 net 或 fault-aware 结论。

[C1](../hcu_megatron/training/training_nu.py)已去掉异步模式下的全局逐波等待。健康副本不参与损坏侧 SELF 和 INTRA_REPLICA。没有本地任务的卡在 [wait](../Megatron-LM/megatron/core/nonuniform_parallel_recovery_transfer.py) 立即返回。健康 donor 仍在本地等待自己的发送请求完成并做设备同步，再释放发送缓冲。严格的“只有接收方等待”尚未实现。DTK/RCCL 上已知单流事件可能早于 COALESCED 请求完成，不能直接删除这道保护。显式打开同步波次时会恢复逐波等卡。

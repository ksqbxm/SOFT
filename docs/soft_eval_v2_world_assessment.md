# SOFT 故障后 WORLD 的用途和替代方案

**32 卡建议把约 1.3 s 当作待验证的节省量。** 在 `268371c` 的 8b、单卡故障、非序列并行路径上，默认 WORLD 主要承载建组协调、屏障和少量统计。迁移、反向梯度和流水线张量使用显式子组。SOFT 已复用持久 store 并按代隔离，重复的开销主要出现在第一次设备屏障。直接把默认后端改成 Gloo 会破坏子组选择与预热。本次仅评估，未更改 WORLD、建组或恢复计时。

## 旧日志中可以分离的时间

[诊断 C5](soft_eval_v2_batch5_timing.md) 来自 `6c434ec` 的 `c5(1).tar.gz`，SHA-256 为 `b94b5aafad4795c0a2fb80cb307481a2c1c20a83a60133fbe6b9a14474ee05db`。以下按同一进程的单调时间戳相减，单位秒。两次均杀 rank 13，64 卡另有闲置 rank 15，已排除其退出路径。

| 项目 | 32 卡 | 64 卡 |
|---|---:|---:|
| 参与新 WORLD 的卡数 | 31 | 62 |
| rank 0 进入 [WORLD 区间](../hcu_megatron/training/training_nu.py#L2262) 到 replace_world 开始 | 0.000028 | 0.000027 |
| rank 0 [replace_world](../experiments/e2e_eval/recovery_diagnostics.py#L89)，含旧组摘除、旧 WORLD 销毁和新默认组对象创建 | 0.058192 | 0.062109 |
| rank 0 返回至首次设备 barrier 完成，含记录组身份和等卡 | 2.010391 | 1.819259 |
| **rank 0 合计 world_rebuild** | **2.068611** | **1.881394** |
| 活动卡各自 world_rebuild 最大值 | 2.069308 | 1.882299 |
| 活动卡返回至首次设备 barrier 完成的最小值至最大值 | 1.999143–2.032523 | 1.811396–1.844785 |

复算用 `measurements/measurements.json` 中 `native.events` 的 `recovery_decision_timing`，按 observer_rank 匹配 `measurements/events.jsonl` 中本卡的 `replace_world`。三段分界依次为 `world_start_ns`、`start_ns`、`end_ns`、`world_end_ns`。从 WORLD 身份事件的 `monotonic_ns` 到区间末仍有 2.010255 / 1.819104 s。这段含懒建连、屏障和等待，不能全部认作 RCCL 内核耗时。上述历史数字已在原 wall 内，不重复加到建组阶段。

93 张活动卡的 `recovery_group_identity` 都显示 **WORLD 的 pg_name 为 0，nonuniform-parallel-active 的为 1**。两组的成员集合相同，每卡实际 group_rank 一致，但句柄不同。此编号来自旧运行，新版并发预热的注册顺序已变，应按 namespace 与成员核验。

## 谁在使用哪个组

| 操作 | 实际路径与影响 |
|---|---|
| 方案协商、成员映射 | [决策](../hcu_megatron/features_manager/nonuniform/nonuniform_recovery_engine.py#L487)由所有幸存者经 store 交换 schema、决策和摘要，早于新 WORLD。[重建](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1037)保留 rendezvous store，按 epoch 和 iteration 加 PrefixStore，按排序后的活动逻辑 rank 压缩编号。闲置卡只清理退出。 |
| WORLD 第一次连接 | [正式环境](../experiments/e2e_eval/config.py#L29)禁用 split，默认组不绑定设备。[显式 barrier](../hcu_megatron/training/training_nu.py#L2266)带本卡 device_ids，触发 NCCL 接口下的 RCCL 建连。仅删除这个调用会把初始化推到下一次默认组 GPU collective。 |
| 对齐子组编号 | [建组前](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1117)用默认组做单个 int64 的 MAX 并取回主机。当前 NCCL 路径用 CUDA，Gloo 分支会用 CPU。无复用、全重建时，[五个命名空间](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1533)每个有新组的批次各对齐一次。不能省去对齐，否则同一数字可能指向不同组。 |
| 恢复后的统计 | [首个普通步](../hcu_megatron/training/training_nu.py#L3329)对峰值显存做默认组 CUDA int64 MAX，正式配置也执行。[timer 汇总](../Megatron-LM/megatron/core/timers.py#L299)在列表非空时对 CUDA float 张量做默认组 all-gather，C5 恢复步分别有 31 / 62 条对应的日志调用。正式 [level 0](../Megatron-LM/megatron/training/training.py#L2416) 的逐步列表为空。 |
| 其余屏障 | [训练结束打印](../hcu_megatron/training/training_nu.py#L263)在两组等大时回落到默认组。[退出分支](../hcu_megatron/training/training_nu.py#L3581)也有默认 barrier。改用 store 时这些位置也要检查，避免在末步才付出建连成本。此处不计无故障启动和未启用的验证、存盘路径。 |
| 迁移、同步计划和就绪 | [P2P 预连接及传输](../Megatron-LM/megatron/core/nonuniform_parallel_recovery_transfer.py#L353)显式使用 recovery_group，即独立 RCCL active 组。[检查](../Megatron-LM/megatron/core/nonuniform_parallel_recovery_landing.py#L139)及[恢复完成屏障、rerun 与计时器屏障](../hcu_megatron/training/training_nu.py#L2465)也绑定 active。梯度序列哈希走 [TP 和对应同步组](../Megatron-LM/megatron/core/nonuniform_parallel.py#L2855)。 |
| 正常训练和提交 | [梯度归约与重分片](../Megatron-LM/megatron/core/nonuniform_parallel.py#L3165)、[段间收发](../Megatron-LM/megatron/core/nonuniform_parallel_p2p.py#L391)、[loss 汇总](../Megatron-LM/megatron/core/nonuniform_parallel.py#L3573)走各自子组。[学习率 MAX](../Megatron-LM/megatron/training/utils/common_utils.py#L271)取 [mp 组](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1735)，不能把 C5 中该调用前后的长等待算作 WORLD 开销。 |

## 收益和正确性

ResiHP 复现版 `8a7397d` 的 `resihp/control.py:219–241,353–366,542–545` 先把销毁计入 comm_abort，随后在 supervisor store 上以 epoch 隔离，为全部 31 个幸存者建立 Gloo WORLD，再用显式训练后端建子组。SOFT 固定 ResiHP 布局时新 WORLD 仅有 30 张活动卡。不能照搬包含闲置卡的同步集合。

- **Gloo WORLD + RCCL 子组。** 32 卡直接相减为 2.068611 − 0.67 = 1.398611 s。若保留 SOFT 原有约 58 ms 的拆卸和建组对象开销，用 ResiHP 的 0.67 s 替换后段，粗估节省 1.34 s。两种估算都假定下游无额外等待。64 卡没有同规模 Gloo 数据，暂不套用 0.67 s。必须显式指定训练子组后端，因为 [new_group](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1196) 当前继承默认后端。[并发预热](../Megatron-LM/megatron/core/nonuniform_parallel.py#L443)还要求默认后端为 nccl。若只改一行，既会跳过预热，也会让 GPU 张量走到错误后端。峰值和 timer 汇总需显式走 active 或改成正确的 CPU 统计。
- **保留未绑定的默认组对象，用 store 协调。** 可先评估此方案。保留 c10d 的成员、组注册及 NCCL 子组创建路径，在首次 GPU 通信前用分代、分轮的 store 做就绪和计数器 MAX，峰值与汇总走已预热的 active。store 本身不能代替默认进程组的编号、子组注册和 GPU 流完成语义。须保留设备完成顺序、超时、失败传播和全员一致的建组顺序，尤其不能在旧子组 abort 尚未结束时提前预热。若只消除表中后段，32 / 64 卡在 rank 0 上最多腾出约 2.01 / 1.82 s，还要减掉替代同步和新增等待。该估算未扣减独立 active 组的建连。
- **验收边界。** 同提交、同布局和 microbatch 配额做对照，分别覆盖全员活动和另有闲置卡。核对成员映射、每组实际后端、组名、预热校验、迁移覆盖、梯度序列、样本、loss、优化器状态、峰值及一次提交。对照从故障到有效提交的 wall、首普通步、稳态和退出时间，复查是否把首次 RCCL 初始化移到了其他阶段。现有资料不能证明已节省上述时间，也不能据此调整 R 的实测参数。

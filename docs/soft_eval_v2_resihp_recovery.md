# 32 卡 ResiHP 复现版与 SOFT 的恢复路径

ResiHP 的实现以只读核对的 `8a7397d` 为准，秒数来自交接结果，未拿到这次 ResiHP 的逐卡事件。SOFT 的历史对照分别来自 [B7 逐卡计时](soft_eval_v2_batch5_timing.md)、T1 和 [阶段 A 隔离探针](soft_eval_v2_batch5_groups.md)。三者的布局、诊断模式和测量边界不同。

| 环节 | ResiHP 32 卡 | SOFT 旧测量 | 解释和本次修改 |
|---|---:|---:|---|
| 重建 WORLD | 0.67 s | T1 rank 0 约 1.95 s | ResiHP 为 Gloo 控制组。SOFT 还在该区间内完成 NCCL/RCCL 的 GPU 建连和 barrier。 |
| 旧组清理 | 0.24 s | T1 rank 0 串行 4.87 s | ResiHP 顺序销毁已静止的组。SOFT 逐个 abort 故障代旧组。改为本卡并发 abort 并等结束，32 卡单独探针全卡最大含等待为 0.813 s。 |
| 训练组 | 12.94 s | B7 rank 0 从 setup 到建组结束共 16.496 s，含 WORLD、决策等 | SOFT 关闭 SP 时只建需要的边界、并发预热。32 卡探针最大含组对象 6.306 s，含 active 子组。 |
| 迁移及验证 | 1.38 s | B7 从建组结束到 setup 结束 4.770 s | SOFT 这里还有等卡、重建、落地。不能当成纯传输比较。 |
| 恢复步到提交 | 3.62 s | B7 rank 0 为 6.705 + 2.634 = 9.339 s | ResiHP 按新布局正常跑。SOFT 旧版健康副本承担整批，本次改为所有活动副本按永久份额参与。 |

ResiHP 的五项合计 18.85 s，距离 wall 19.31 s 还有约 0.46 s，包含探测、决策、一致性和未标记间隙，缺少更细事件。其退化比为 3.419 / 2.839 ≈ 1.2043。SOFT 的验收单独要求 wall ≤ 19.3 s、故障后稳态 / 同口径无故障稳态 ≤ 1.2。**新版本尚待集群实测**。原始分配按 32 卡计费，保持 fault 到首个恢复提交的 wall，不移出必要的同步、GC 或状态安装。net 仅抵扣一次故障后普通步，`recovery_credit_steps=1`。

## 控制组与训练组

- ResiHP 的 `resihp/control.py` 中，`dissolve_world` 调用 `destroy_training_groups`，逐组执行 `destroy_process_group`，最后销毁 WORLD。`form_world` 用 supervisor store、epoch 前缀和全部幸存者重建 Gloo WORLD。此时 rank 15 仍可参与控制。后续为各训练成员建立 TP、边界、执行、梯度及迁移组。默认 `_warm_up_groups` 在本卡顺序做单元素 all-reduce 和 GPU 同步。没有证据说明 0.24 s 来自并发 abort。
- SOFT 的 [WORLD 替换](../Megatron-LM/megatron/core/nonuniform_parallel.py) 先移出失效子组、销毁旧 WORLD，按活动成员重建 NCCL WORLD。[训练循环](../hcu_megatron/training/training_nu.py) 在计完 `world_rebuild_ms` 前执行设备 barrier。首个普通步的峰值归约等路径仍对默认组直接使用 CUDA tensor，不能只把 backend 切成 Gloo。保留 WORLD 和旧子组清理的既有顺序，关闭延后 abort、句柄复用和拓扑复用。多卡的并发 abort、只建可用组并发预热已经分开验证，组合路径仍需复测。
- 旧 SOFT 的 rank 0 串行计时和全卡临界路径不同。32 卡探针串行含等待 6.657 s，并发含等待 0.813 s。T1 WORLD 加上两项探针约为 9.069 s，第二个全员 active 组已在预热内。这是组建阶段的估算，不能从旧 wall 直接扣减得出新 wall。

## 恢复步、数据与闲置卡

ResiHP 的 `resihp/qwen_worker.py` 在新计划落地后按常规调用 `ctl.training_step()`、检查 loss、同步设备并提交进度。`resihp/measurements.py` 的恢复步从 rank 0 的 `step_start` 记到 `commit`。SOFT B7 rank 0 的 6.705 s 只到 `step_end`。该卡 21.266 s 已就绪，却到 27.972 s 才结束恢复步，期间没有前后向服务记录。健康 rank 16 承担 32 个 microbatch，耗时 7.312 s，比 rank 0 早约 0.61 s 开始。两张卡的耗时有重叠。

- 生产恢复在迁移完成后校验梯度同步序列，活动组对齐，恢复步统一为 `NORMAL`。上一代 donor-only 计划若非空直接报错。历史分摊函数仅用于离线兼容性测试，不从 planner、stub 或 B7 自动选择。账本继续识别第一个恢复步并报告正常 loss。旧 `recovery_metrics` 中的健康副本抢先前向等待仅适用于原策略，解析器将其作为可选原生日志。
- 8b 32 卡的固定对照保留 rank 13 故障，rank 15 闲置。修复侧 TP 4/4/4/2，层区间 [0,11)、[11,21)、[21,31)、[31,36)，末段成员 12、14。SOFT 原成员 15 参与决策，随后仅执行旧组清理，不进入 30 卡新 WORLD，不提供迁移源。该卡启动后台 abort 并销毁旧 WORLD 后退出，不参加活动成员的 abort 等待或提交。退出不代表本卡所有后台 abort 都已有完成记录，复测应检查其退出状态和其他卡是否顺利重建。正常份额 16/16。B7 回放仍固定深流水布局，恢复步和普通步均为 15/17。
- 从 `consumed_train_samples` 精确续接，不回退、不双读，直接建立长期迭代器。每个副本按新偏移取完整不重叠窗口。保留 `average_loss_across_microbatches=False`，累积后由 `finalize_model_grads` 统一按全局 microbatch 数缩放一次。CPU 覆盖 32 卡 16/16、15/17 和 64 卡 16/16/16/16，单次及循环采样的样本顺序、loss、AdamW 更新都与未中断参考比较。

## 旧状态回收及验收

旧 rank 0 提交时约 10.698 GiB 只属于旧状态。保留迁移期间必要的源张量，等待传输和目标校验完成，才清除旧运行时的参数/桶映射、旧 DDP 钩子和梯度、旧 optimizer 的 master 与 Adam 引用。初始 P2P 可能保留旧 config 的绑定方法，也一并解绑。健康副本仍使用自己的 optimizer。在替换卡上同时更新 `train` 与外层 `pretrain` 的模型、优化器、调度器、配置和通信引用。迁移函数返回后再做 GC 和 `empty_cache()`，不强行调整张量 storage，不清掉新对象共享的存储。

正式运行无需 B7 或 timer。每个重建 rank 在恢复提交后、首个普通步之前，于 `attempts/*/ranks/*.log` 输出一次 `recovery_state_release`，包括 rank、提交 iteration、`allocated_before_gc`、`reserved_before_gc`、`allocated_after_gc`、`reserved_after_gc` 和 `live_old_only_storage_bytes`。前后两组计数包围 GC 和清缓存，部分旧引用在进入 GC 前已解除。弱引用按唯一存储去重，排除新状态仍使用的存储。验收逐卡检查 parameters、gradients、fp32_master、exp_avg、exp_avg_sq 五项全部为零，并检查实际峰值。该检查不插入设备同步或集体操作。零残留不等于迁移瞬间零额外峰值。

# 第 5 批 · 8b 验收记录

## 证据边界

- 第一阶段四个包的本地 SHA-256 均与校验文件一致。groups 为 `1e65fb7b2a5fc03d9955c6e414ef0696155722acaa55bf067661791d5e6c1fe7`，c5 为 `1c263b8592fc367891febfbff43fb7d13d887d1eaf432c7787cb13e8ec29f6a1`，s15 为 `3a74d4b82a4aee834faba634d2c998f068298665deeadf9462716939f3ce944f`，b7 为 `1498f20dcd3274b5ec052fa1aad1a9aaa91e57cfdf3b9d23d98a9f3948ab522b`。
- [6c434ec 补跑](soft_eval_v2_retry.md)固定旧建组路径、SOFT 32 卡 S15 on/off 和 32/64 卡 C5，均为诊断。两包校验一致，四项均为 ok。[S15](soft_eval_v2_s15.md) 实测支持[四方关闭重叠](soft_eval_v2_handoff.md)。需要另行在新生产路径做端到端验证。新版本正式控制器也在训练镜像的 node rank 0 上复查 helpers_cpp，并验证实际缓存参数。
- [逐卡时间与 A/B](soft_eval_v2_batch5_timing.md)、[建组与 C1](soft_eval_v2_batch5_groups.md)、[逐卡显存](soft_eval_v2_batch5_memory.md)、[Q 留出与 B9](soft_eval_v2_batch5_q.md)分别记录原始结果、修正和待验证项。旧文档的候选是各批次的历史快照。
- 与 ResiHP 比较只用[本轮正式配置](soft_eval_v2_resihp_holdout.md)，包括同设置的 baseline32。要求 timing level 0、profile 关闭、命中实际 8b 校准库、统一关闭梯度重叠。T1 约 3.45 s 和 B7 约 3.20 s 都开了 level 2 和梯度重叠，仅作历史诊断。精简校准的 profile 也不充当正式 step。
- [与 ResiHP 的实现差异及状态回收](soft_eval_v2_resihp_recovery.md)和[释放后候选及 H(R)](soft_eval_v2_pinresihp.md)给出 CPU 夹具重算。两个固定布局单独留出，只检查模型误差及相同布局下的运行差异。生产验收使用按实际 Δ 自由搜索的 prod32、prod64，未测项留空。

## 目标表

| 对象 | 无故障 s | 故障后 s | 退化倍数 | wall s | net s | 建组 s | 未归属 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResiHP 复现版 8a7397d，32 卡，用户提供 | 2.839 | 3.419 | 约 1.20 | 19.31 | 15.89 | 12.94（训练组） | |
| SOFT 32 卡目标 | ≤2.32 | ≤2.43 | ≤1.20 | ≤19.30 | ≤15.89 | ≤10 | ≤5 |
| SOFT 64 卡目标 | ≤2.51 | ≤2.63 | | | ≤28 | ≤12 | ≤5 |
| SOFT prod32 实测 | | | | | | | |
| SOFT prod64 实测 | | | | | | | |

32 卡以 ResiHP wall 19.31 s、net 15.89 s 作对照。按先前指定的 19.3 s 作为 SOFT 的更严 wall 目标。旧 net ≤24 s 仅作历史参考。两者都从故障计至下一次有效提交，net 扣一次故障后稳态 step，19.31 − 3.419 = 15.891 s。退化以未舍入值判定，ResiHP 两个已公布 step 相除约 1.2043。Q、R、显存的独立验证门限分别为 ±10%、±25%、±15%。分组阶段需区分 WORLD、abort 与训练子组。

## 需要补齐的证据

1. 在 prod32 和 prod64 的 comparison.json 中复核每卡是否复用了长期迭代器，比较 restore 返回至 training_log 入口和日志内耗时。重点检查 32 卡 rank 16、28，连同首个普通步一起看。若仍有长空档，先区分迭代器销毁、设备同步和日志汇总。保留所有提交必需的工作。
2. [精简校准](soft_eval_v2_calibration_plan.md)用 A/B/C 各两次、D 留出一次，先于正式对照采集。优先确认 TP1 首段代价、TP8 及边界广播。重建包含 rendezvous_accounted 的计时残差，记录梯度带宽来源。不得用旧的非握手残差重复抵扣。取独立 Q 留出和同布局净恢复误差验收。
3. 在新建组默认路径上检查每次恢复的 abort、建组、首步、重试和实际分配，复测 B7 的 reserved 及首个普通步的旧存储。建组探针只提供估计。调试回退的环境变量用于直接生成诊断 spec，正式配置不放开诊断环境变量。
4. [第 5 批控制器](soft_eval_v2_resihp_holdout.md)使用原有 atomic256 窗口，仍仅 8b、32/64 卡、no_fault 和 single_gpu。核对共享索引对应的实际样本数，确认校准指纹和候选日志，去掉所有诊断参数。逐 D 对应 --reference-mtti-seconds，首轮用 1800。重算每个 D 的实际候选，发生变化必须补对应的独立实测，不能复制另一 D 的测量。对未命中校准、丢提交或报错的行不填绝对吞吐。

## 与诊断 C5 的对照

单位为秒。生产数据待回传。下表的稳态使用各自规定窗口，另按故障后的相同步序列出 C5 第 6–8 步为 3.006711 / 3.411129 s。开关、计时级别、布局和恢复路径均可能变化，差值不能直接解释为一项优化的收益。

| 指标 | C5 32 | prod32 | C5 64 | prod64 |
|---|---:|---:|---:|---:|
| 故障至最慢建组结束 | 19.669902 | | 17.993272 | |
| 恢复步 | 5.935838 | | 5.495103 | |
| step_end 至 commit | 2.943870 | | 2.999013 | |
| wall 至 recovery_commit | 30.480012 | | 27.867212 | |
| 故障后稳态，C5 第 10–14 步，生产第 5–7 步 | 3.006002 | | 3.431491 | |

[逐卡复核](soft_eval_v2_batch5_timing.md)记录了时钟和等待区间。[报告说明](soft_eval_v2_resihp_holdout.md)列出差值、窗口、覆盖检查和各卡字段。

### D = 600 s

| 卡数 | Δ s | 校准命中 | 布局 / microbatch | 无故障 s | 恢复首步 s | 首个普通步 s | 故障后稳态 s | 建组 s | 未标记 s | net s | Q 误差 | R 误差 | 峰值 GiB |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4800 | | | | | | | | | | | | |
| 64 | 2400 | | | | | | | | | | | | |

### D = 1800 s

| 卡数 | Δ s | 校准命中 | 布局 / microbatch | 无故障 s | 恢复首步 s | 首个普通步 s | 故障后稳态 s | 建组 s | 未标记 s | net s | Q 误差 | R 误差 | 峰值 GiB |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 14400 | | | | | | | | | | | | |
| 64 | 7200 | | | | | | | | | | | | |

### D = 7200 s

| 卡数 | Δ s | 校准命中 | 布局 / microbatch | 无故障 s | 恢复首步 s | 首个普通步 s | 故障后稳态 s | 建组 s | 未标记 s | net s | Q 误差 | R 误差 | 峰值 GiB |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 57600 | | | | | | | | | | | | |
| 64 | 28800 | | | | | | | | | | | | |

## 关闭重叠与 C5 对照的本地验证

独立工作树用下方相同 pytest 选项，一次运行 `experiments/e2e_eval/tests`、`tests/unit_tests/recovery_semantics`、`tests/unit_tests/nonuniform/test_recovery_group_defaults.py` 及 `tests/unit_tests/recovery_decision` 中的 `test_e1_reduced.py`、`test_resihp_pin.py`。338 项通过，0 失败，9 条警告。与 230633b 的测试范围有交集，不累加或据此计算通过数增减。

本地 dry-run 覆盖 6 次正式训练，生成的 spec 均为 off。用补跑原始事件重算 31 + 62 张活动卡的空档。离线模拟生产报告输入时补入新迭代器标记并选择对齐窗口，逐卡差值归零。这只校验解析和基准值，无法验证生产训练中的迭代器生命周期。

## CPU 验收（230633b）

在独立工作树关闭 pytest 插件自动加载，统一使用 `python -m pytest --noconftest -q -o addopts='' --disable-warnings --tb=short`，每组一次计数。两组无重叠，合计 515 通过。首轮调试时新增 abort 时钟所需的两个测试替身缺失 perf_counter_ns，补全测试时钟后按完整分组复测。没有把单独复测重复累计。

| 测试范围 | 通过 | 失败 |
|---|---:|---:|
| tests/unit_tests/recovery_decision | 187 | 0 |
| experiments/e2e_eval/tests、tests/unit_tests/recovery_semantics、tests/unit_tests/nonuniform/test_recovery_group_defaults.py | 328 | 0 |

本轮包含 7 次合成校准到 require 加载、留出防污染、同步和异步梯度路径、空闲卡、正常恢复步样本与 Adam 更新、旧存储弱引用和相同 wall 的分段合计。已另在 CPU 上执行精简网格生成和校准、正式对照的两次独立预演。没有用这些结果替代集群真值，也未重跑下方完整十文件协议。

## CPU 回归（21eef9e 历史基线）

基线为补跑提交 6c434ec，候选为本次第 5 批工作树。按[十文件协议](soft_eval_v2_batch2_review.md)依次整组执行，禁自动加载插件，`--noconftest -o junit_family=xunit1`。两份 XML 的 260 个用例 ID 完全相同。定向复测不并入整组统计。

| 范围 | 通过 | 失败 | 跳过 | 说明 |
|---|---:|---:|---:|---|
| nonuniform 补跑提交 | 227 | 32 | 1 | 一次整组，2647.11 s |
| nonuniform 第 5 批 | 231 | 28 | 1 | 一次整组，1354.57 s，未新增失败 |
| 评测脚本 | 154 | 1 | 1 | 首轮，四规模摘要用例后续单独复测 |
| recovery_decision、recovery_semantics 和新建组测试 | 330 | 1 | 0 | 首轮，搜索时限后续单独复测 |

- 变化仅有 test_nonuniform_parallel_seq_par.py 中 TestBoundaryReshardGlooOracle 的同一个双向边界用例，参数为 False-True-widths0、True-False-widths0、True-False-widths1、True-True-widths0。基线四次均为队列 Empty 超时。两轮机器负载不同，不能认定四项均为代码修复。共同失败包括批量和参数校验、断言匹配、重复包装及缺少 CUDA、ProcessGroupNCCL、flash_attn 等。跳过项依赖 CUDA。
- 评测脚本的 test_four_scale_cli 发现新 index_cache_policy 字段改变固定摘要。仅剔除该新字段就恢复原十份配置的摘要。测试改为单独断言其值为 require 并继续校验旧字段原始摘要，单项复测通过。目录符号链接与 junction 权限不足跳过一项。
- 8b 的 256 卡 CPU 拓扑搜索用例首轮 247.7 ms 超过 200 ms，另有多进程测试同时运行。保持原时限单独复测，8b 为 150.1 ms，14b 为 573.4 ms，两项通过，搜索均被预算截断。单独复测不能消除负载下的时限风险。这里只进行 CPU 模拟，未在集群启动上述规模。

# 第 4 批 · 8b 诊断复核及集群采集

## 输入

按文件内容核对四份归档。目录外的 `all_diag_report.txt` 只作索引，测量来自原始记录。数据包均留在原处。

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| diag_jit_raw_20261212.tar.gz | 10,584,560 | `3c74e8585231eea479d62600caded25a7087a232d236de360fdbe4123cff5354` |
| t1_soft32_64_raw.tar.gz | 3,220,860 | `b9520097590c6e673942b593751a01b0ca6782488286b3dcff00ae9d7de5d999` |
| s15_timers_and_ranks_20261212.tar.gz | 1,848,445 | `125b7ce5e9be53bb1623a70fff634a1166e65a31df54b143feae7d10040da62c` |
| raw_ok_all_20261212.tar.gz（清单名 raw_ok_all_20261212_tar_1.gz） | 135,252,843 | `fd508604b24ab5c815d70ef239f16f868e943912f80967d6ddfbfd240c2a05dc` |

- [RCCL 逐组、逐卡与 R 对账](soft_eval_v2_rccl_timing.md)给出按旧 PG 身份配对的十次 abort、两次全员连接和 64 卡的时间差。单卡组也可能超过 0.9 s。先验回放的建组 17.971 / 20.111 s 与实测最慢卡 18.482 / 21.249 s 共用数据。完整 R 还要与同配置独立实测 net 比较，在误差进入 ±25% 前不作 fault-aware 结论。
- [源码与探针](soft_eval_v2_abort_topo.md)区分公开 RCCL 的 500 ms 轮询上限和实际 DTK 版本的阻塞归因。并发预热、按需建组、拓扑复用及并发 abort 只进探针。训练的延后 abort 和通信器复用继续默认关闭。
- [Q 的留出检验与 TP8 敏感性](soft_eval_v2_profile_holdout.md)记录两次运行混写的证据。rank 28–31 的同步尾已经落入末次后向，计入 Q 的是越过全局计算完成点的部分。新运行按步读取当前 runtime 的布局，保留同一文件的恢复前后记录。

## 一键采集

在 zz-login02 的独立干净 SOFT 工作区运行。使用已有的 8 节点分配，仅创建 job step。没有 SLURM_JOB_ID 时会列出运行中的作业，请输入本人获准使用的作业号，也可以显式传 `--jobid`。不要自动借用共享账号下的其他作业。可用 `--nodelist` 限定节点。

```bash
python3 -B scripts/batch4_cluster.py --only groups,c5,s15,b7 --checked-run
```

默认在 `/public/home/qianyj1/harry/lxh/e2e_runs/` 新建 `soft_b4_YYYYMMDD`，预演目录加 `_preview`。可显式指定该父目录下的新名称。目录、归档或校验文件已存在时退出。检查可用空间至少 200 GB 后才用 check_idle.py 实测，要求 8 台合格空闲节点，然后渲染 dry-run，通过后进入实际采集。只预演用 `--dry-run`，该模式不查空闲。`--only` 支持单项或逗号分隔的多个不同项目，按参数中的顺序串行运行。默认只运行阶段 A 的四项。`--only calibration` 仍是完整 E1 网格，`--only all` 也包含完整网格，本次均不运行。所有 srun 的 stdin 为 DEVNULL，等价于 `< /dev/null`。

前台按一次 Ctrl-C，或核实控制器 PID 后向这个 PID 发 SIGTERM。脚本停止派发并清理本次 srun 进程组，各节点只按本次 cidfile 回收容器。不要取消共享作业，不要按进程名批量停止。中断时保留已有目录，重新运行另取新名。阶段 A 以一小时为目标，不设强制一小时作业终止。按原始 lifecycle 估算，32 卡无故障五步约 139 秒，32/64 卡故障七步约 184/197 秒。T5 三次八卡探针共约 163 秒，未实测新多机探针。下表按正常启动、无重试估计，预检与打包另计约 1–3 分钟，合计约 44–63 分钟。

| 项目 | 实际运行次数 | 预计耗时 | 产物 |
|---|---|---:|---|
| groups | 32/64 卡各 6 次建组与拓扑、4 次 abort，另各 1 次汇总检查 | 22–32 分钟 | `groups.tar.gz` |
| c5 | 32/64 卡各 1 次 single_gpu，各 14 步 | 7–9 分钟 | `c5.tar.gz` |
| s15 | 32 卡 SOFT on/off、ckpt off/on 各 1 次，各 20 步 | 11–14 分钟 | `s15.tar.gz` |
| b7 | 32 卡固定布局 1 次 single_gpu，14 步 | 3–5 分钟 | `b7.tar.gz` |

以下路径相对输出目录。SOFT 各训练 run 保存 `measurements/nu_profile_rankN.jsonl`、`events.jsonl`、`measurements.json`、`steps.csv`，逐卡 stdout 位于 `attempts/0/ranks/rank-N.log`。控制端记录 `collection.json`，失败项保留日志并使最终退出码非零。每一项完成就在输出目录内单独生成表中的压缩包及同名 `.sha256`，输出 `Archive ready` 后即可取走这一对文件。包中包含本项的 `collection.json`、运行证据、共享的源码和预检记录，排除其他项、缓存和快照。失败项也会打包排查，查看 `failures` 区分是否成功。dry-run 不打包。

| 项目 | 相对路径 | 核验 |
|---|---|---|
| 校准 | `calibration/layouts.txt`、`grid/`、`raw/布局/r1..r3/`、`probes/`、`e1_fit.json`、`timer_diff.json`、`library/calibration_*.json`（均在 calibration 下） | 8b E1 使用一机或两机的微基准，36 GiB 筛选，三次各十步。每次单独保留 profile_rankN、context、train.log 和完成标记。训练场景只开 32/64 卡。 |
| 建组 | `groups/32/` 和 `groups/64/` 的各模式目录、`layout.json`、`topology/节点.xml` | 每个规模有一份 checks.log。逐模式查看 worker.log、rank-N.json 和 result.json。拓扑对照核对 rank-N.rccl.log 的文件加载及 topo 秒数。 |
| B7 | `b7/soft-8b-single_gpu-r0/measurements/c5_b7.json` | 固定第 2 批 rank 13 的 15/17 microbatch 候选，核对 TP1 卡和每张卡的显存。 |
| C5 | `c5/32/soft-8b-single_gpu-r0/measurements/c5_b7.json`，64 同结构 | 比较最后建组至第一笔实际工作，检查预连接两端记录。 |
| 无故障 | `s15/on/soft-8b-no_fault-r0/`、`s15/off/soft-8b-no_fault-r0/` | 另有 `s15/ckpt/off/ckpt_restart-8b-no_fault-r0/`、`s15/ckpt/on/ckpt_restart-8b-no_fault-r0/`。四组均为 32 卡、9/9/9/9，ckpt 不写检查点，收发设置保持原值。 |

校准输出单独保存，不覆盖仓库已有的实测库。烟测沿用 `build` 模式和仓库校准目录，须查看日志确认实际命中的库或冷启动。单次诊断不能代替校准验收。建组对比依次运行 serial-all、parallel-all、serial-used、parallel-used、topo-dump、topo-reuse，再对照 control、parallel-abort、defer-abort、parallel-defer-abort。两类探针各自有对照组，耗时不能跨探针相减。

## C5 与 B7 的判读

`python3 scripts/batch4_measurements.py /path/to/soft-8b-single_gpu-r0` 可重放单次运行。T1-32 / 64 旧数据最后建组至首笔启动约 2.626781 / 4.572563 s，至完成 2.635823 / 4.582961 s。历史启动时间由结束减耗时估算。新事件记录实际调用的主机墙钟，滤掉没有本地工作的空调用。跨节点比较依赖时钟对齐，先查看 fault_start_spread_s。它仅是对齐线索。

新报告分别给出各卡 report、coverage、preconnect 时长，分轮的配对数、最慢端耗时和从最早进入到最后退出的墙钟跨度，保留两端原始事件。检查计划边数、同一轮两端一致、同一卡同轮至多一条边。旧日志缺分轮事件时 plan_verified 为 false。跨轮没有全局栅栏，时间段可能交叠，各轮跨度不能求和代替关键路径。复测要对齐分配、布局、传输字节和卡数，若 planner 选了不同布局，单列结果。现有日志不足以把全部空档归于惰性建连。沿用第 3 批的步后提交打点，不合入外部 patch。

补发的逐卡 commit 再次确认，T1-32、T1-64、T5 在恢复步 3 的最大值均为受损副本 rank 15 的 36,968,404,480 B。首个普通步 4 的最高值均在受损侧 rank 0–3，为 41,265,188,864 B，健康侧最大为 26,298,093,056 B。相近的全局峰值不能判断来源，也不能证明占用来自旧状态。

T1-32、T1-64、T5 的坏副本 rank 0 均出现两次 `Setting up DistributedDataParallel`，各 11 桶，中间构建优化器。FP32 梯度按填充后 560,370,688 个元素计，单份为 **2,241,482,752 B（2.088 GiB）**。第一次来自恢复时的 setup_model_and_optimizer。落地时替换模型参数、清理旧梯度别名和 wrapper 引用，再按新参数重建 DDP。历史日志没有逐分配生命周期，无法确认是否同时驻留。

- 逐卡 `recovery_ddp_memory` 在模型建好、DDP1、优化器、清旧引用、DDP2、落地、恢复提交及首个普通步后记录 allocated / reserved（字节）。健康侧没有重建时只看提交和普通步。逐卡峰值与旧状态分类继续查 rank 日志的 `recovery_memory_rank` 记录。
- 用 StorageWeakRef 按存储去重跟踪第一次 FP32 梯度。先核对 ddp1_grad_bytes，再看 ddp1_live_bytes 在 ddp1_cleared、ddp2、first_ordinary_step 的变化。正数表示仍有存储存活，零表示原存储对象均已失效，空值表示未观察到目标缓冲。缓存分配器保留 reserved 或异步工作尚未结束时，释放存储对象并不意味着物理显存立即回收。
- B7 保留原 8 段候选，按 `NU_PREALLOC_VRAM_GB=36` 即 38,654,705,664 B 比较 TP1 的预测 35.9 GiB、逐卡峰值和角色。这个布局与历史 T1 的 TP8 首段布局不同。检查两次 DDP 时须同时看 C5 的实际布局，不能将 2.088 GiB 套到所有卡。

## S15 的无故障证据

从 s15 中各 32 卡 no_fault 的 rank-31.log 取迭代 3、4、5，算术平均，单位为 ms。原始 Megatron 只留下各项的跨卡最大值。此处用于判断诊断方向，独立于正式稳态窗口。

| 运行 | 每步 | forward-backward | backward-compute | all-grads-sync |
|---|---:|---:|---:|---:|
| T1 SOFT | 2423.27 | 2368.08 | 1193.71 | 1.31 |
| T2 checkpoint | 2103.10 | 2046.27 | 1045.12 | 104.59 |
| T4 checkpoint balanced | 2009.53 | 1949.57 | 939.30 | 113.26 |

T1 相对 T2 每步多 320.17 ms，前后向多 321.81 ms。各行内的计时项有包含关系，跨卡最大值也可能来自不同卡。梯度重叠可以把同步等待移入反向。现有数据无法分离收发、TP 广播、梯度等待与调度差异。

新诊断用 `--timing-log-level 2 --timing-log-option all`，Megatron 在打印进程的 `times across ranks (ms)` 块输出每张卡的值，SOFT 的逐卡 profile 另存。SOFT 收发按 Megatron 对应的前向、反向和组合调用名计时。开启 P2P 重叠时，先在调用流记录事件，等所有收发提交后再结算，避免每笔发送进行设备同步。这一口径包括调用流暴露的接收依赖和组内广播等待，后台发送的完整链路时间需另查 profile。

A/B 先按同卡同一步对比前向与反向收发、末次后向、梯度等待，再比最慢卡与整步差。B 用 `--nonuniform-overlap-grad-reduce off` 关闭梯度重叠，必须等异步 handle 完成并清空。故障路径仍依赖梯度重叠，此处只对无故障诊断开放。第 5 批根据回传数据决定修复项。

## 本地验收

| 测试范围 | 结果 |
|---|---|
| `experiments/e2e_eval/tests`、`tests/unit_tests/recovery_semantics`、`tests/unit_tests/recovery_decision` | 458 通过，9 条警告 |
| 固定十文件 nonuniform，按 JUnit 节点 ID 比较 | 第 3、4 批均 231 通过、28 失败、1 跳过，状态差异 0 |
| 单独复核最终采集计划、预连接汇总和 spec | 9 通过，与第一行部分重叠，不累加 |

十文件套件仍返回非零退出码。核对工具为 `scripts/compare_nonuniform_junit.py`。集群脚本只在本地验证了命令渲染、打包和记录检查，未运行 Slurm、Docker、RCCL 或 GPU 训练。新探针的耗时、首传前空档缩短量、DDP1 实际释放时点和 A/B 收益待测。

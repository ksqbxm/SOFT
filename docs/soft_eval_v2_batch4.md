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

在已分配的作业内、宿主机仓库根目录运行。代码和全新输出目录均应位于已挂载的 `/public/home/qianyj1`。默认读取 SLURM_JOB_ID，也可从登录节点显式传 `--jobid 123456`，将示例数字替换成自己的运行中作业号。可用 `--nodelist` 限定候选节点。脚本只用现有分配，先查空闲卡，再串行执行各项。全套需 8 台每台 8 卡的节点。

```bash
python3 scripts/batch4_cluster.py /public/home/qianyj1/soft_b4_preview --dry-run
python3 scripts/batch4_cluster.py /public/home/qianyj1/soft_b4
```

第一条只生成本地命令计划和训练 spec，校准仅示例展示一机和两机命令。第二条运行全套。所有 srun 的标准输入由 Python 设为 `subprocess.DEVNULL`，等价于 `< /dev/null`。参数直接按列表传递，无需 shell 插值或 heredoc。torchrun 使用 `LAUNCH_BACKEND=torchrun`。每次使用新目录，以下命令可按需执行单项。

```bash
python3 scripts/batch4_cluster.py /public/home/qianyj1/b4_cal --only calibration
python3 scripts/batch4_cluster.py /public/home/qianyj1/b4_pg --only groups
python3 scripts/batch4_cluster.py /public/home/qianyj1/b4_mem --only b7
python3 scripts/batch4_cluster.py /public/home/qianyj1/b4_gap --only c5
python3 scripts/batch4_cluster.py /public/home/qianyj1/b4_nf --only s15
```

以下路径相对输出目录。每个实际训练 run 各自保存 `measurements/nu_profile_rankN.jsonl`、`events.jsonl`、`measurements.json`、`steps.csv`，逐卡 stdout 位于 `attempts/0/ranks/rank-N.log`。控制端记录 `collection.json`，失败项保留日志并使最终退出码非零。打包输出目录旁的同名 `.tar.gz` 和 `.tar.gz.sha256`，跳过数据缓存与快照。dry-run 不打包。

| 项目 | 相对路径 | 核验 |
|---|---|---|
| 校准 | `calibration/layouts.txt`、`grid/`、`raw/布局/r1..r3/`、`probes/`、`e1_fit.json`、`timer_diff.json`、`library/calibration_*.json`（均在 calibration 下） | 8b E1 使用一机或两机的微基准，36 GiB 筛选，三次各十步。每次单独保留 profile_rankN、context、train.log 和完成标记。训练场景只开 32/64 卡。 |
| 建组 | `groups/32/` 和 `groups/64/` 的各模式目录、`layout.json`、`topology/节点.xml` | 逐模式查看 worker.log、check.log、rank-N.json 和 result.json。拓扑对照核对 rank-N.rccl.log 的文件加载及 topo 秒数。 |
| B7 | `b7/soft-8b-single_gpu-r0/measurements/c5_b7.json` | 固定第 2 批 rank 13 的 15/17 microbatch 候选，核对 TP1 卡和每张卡的显存。 |
| C5 | `c5/32/soft-8b-single_gpu-r0/measurements/c5_b7.json`，64 同结构 | 比较最后建组至第一笔实际工作，检查预连接两端记录。 |
| 无故障 | `s15/on/soft-8b-no_fault-r0/`、`s15/off/soft-8b-no_fault-r0/` | 32 卡同配置，A 为默认重叠，B 只关梯度重叠，收发重叠保持原值。 |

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

新诊断用 `--timing-log-level 2 --timing-log-option all`，Megatron 在打印进程的 `times across ranks (ms)` 块输出每张卡的值，逐卡 profile 另存。SOFT 收发按 Megatron 对应的前向、反向和组合调用名计时。开启 P2P 重叠时，先在调用流记录事件，等所有收发提交后再结算，避免每笔发送进行设备同步。这一口径包括调用流暴露的接收依赖和组内广播等待，后台发送的完整链路时间需另查 profile。

A/B 先按同卡同一步对比前向与反向收发、末次后向、梯度等待，再比最慢卡与整步差。B 用 `--nonuniform-overlap-grad-reduce off` 关闭梯度重叠，必须等异步 handle 完成并清空。故障路径仍依赖梯度重叠，此处只对无故障诊断开放。第 5 批根据回传数据决定修复项。

## 本地验收

| 测试范围 | 结果 |
|---|---|
| `experiments/e2e_eval/tests`、`tests/unit_tests/recovery_semantics`、`tests/unit_tests/recovery_decision` | 458 通过，9 条警告 |
| 固定十文件 nonuniform，按 JUnit 节点 ID 比较 | 第 3、4 批均 231 通过、28 失败、1 跳过，状态差异 0 |
| 单独复核最终采集计划、预连接汇总和 spec | 9 通过，与第一行部分重叠，不累加 |

十文件套件仍返回非零退出码。核对工具为 `scripts/compare_nonuniform_junit.py`。集群脚本只在本地验证了命令渲染、打包和记录检查，未运行 Slurm、Docker、RCCL 或 GPU 训练。新探针的耗时、首传前空档缩短量、DDP1 实际释放时点和 A/B 收益待测。

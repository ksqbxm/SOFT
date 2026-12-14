# 第 5 批补充 · 校准、生产与固定布局对照

## 集群执行

在 zz-login02 的 /public/home/qianyj1/harry/lxh/SOFT 获取 fix/soft-eval-v2，并按交付的完整提交号新建 detached 工作树。检查 HEAD 和 git status --porcelain 后从新树根运行。使用已有 8 节点分配。若已在 268371c 或 230633b 完成精简校准且校验通过，可直接复用该库，只在新工作树执行第二条命令。若尚未采集，先运行第一条命令。第二条命令提示重叠选项时输入 `off`。不要在仍占用节点的 C5 运行上叠加 step。

```bash
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_e1_20261213 --only calibration --build-missing-index --checked-run
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_prod_store_20261213 --only baseline32,prod32,prod64,pin-resihp,pin-top1 --calibration-root /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_e1_20261213/calibration/library --overlap ask --build-missing-index --checked-run
```

- [控制器](../scripts/batch4_cluster.py)在共享目录检查可用空间至少 200 GB。实际输出目录及带 _preview 的预演目录都必须全新。提示时输入本人可用的原分配作业号。check_idle.py 在分配内实测节点，预演成功后才启动采集。所有 srun 子进程以 DEVNULL 作为 stdin，等效于 < /dev/null，只起 step。停止时在前台按 Ctrl+C，或从另一终端给本次打印的 controller PID 发 SIGTERM。不要执行 scancel 或按共享用户名批量杀进程。
- 单跑时仅改 --only 的列表，保留同一库、相同重叠设置，另选全新输出目录。pinresihp 是 pin-resihp 的别名。尚未校准时也可用一次 --only calibration,baseline32,prod32,prod64,pin-resihp,pin-top1，省略 --calibration-root。没带 baseline32 时退化倍数留空，不借用其他运行。正式和固定布局默认 `--overlap off`，交互模式 `--overlap ask` 也只接受 `off`。训练实参和报告均检查关闭证据。依据见 [S15](soft_eval_v2_s15.md)。
- 训练镜像先核验 helpers_cpp 和本工作树来源。共享索引位于 /public/home/qianyj1/harry/lxh/e2e_runs/data_cache。显式 --build-missing-index 允许先记录路径、键和策略再构建。每项单独输出同名 .tar.gz 与 .tar.gz.sha256，运行失败也保留日志。校准失败时不能用旧库继续。

| 阶段 | 次数 | 预计耗时 | 关键产物（相对各自输出目录） |
|---|---:|---:|---|
| calibration | 7 次训练、2 个探针 | 30–55 分 | calibration/e1_fit.json、timer_diff.json、library/calibration_*.json、raw、probes |
| baseline32 | 1 | 2–5 分 | baseline32/auto/comparison.json |
| prod32 | 1 | 3–6 分 | prod32/auto/comparison.json |
| prod64 | 1 | 4–8 分 | prod64/auto/comparison.json |
| pin-resihp | 2 | 6–12 分 | pin-resihp/equal/comparison.json、pin-resihp/optimal/comparison.json |
| pin-top1 | 1 | 3–6 分 | pin-top1/top1/comparison.json |

合计约 48–92 分钟，首次编译、缓存、容器启动和节点等待可能延长。每次对照的原始 measurements/、attempts/、spec.json 在同级 soft-8b-场景-r0 下。逐项 collection.json 记录退出状态、命令和失败。校准与对照结果的文件名、模型与硬件指纹都应保留。

[外层引用回收和两仓实现对照](soft_eval_v2_resihp_recovery.md)说明 WORLD 后端、abort 顺序、恢复步和回收验证的差异。

## 动态端口与校准库复用

第二步更换工作树与产物目录，继续指定第一步的 `soft_b5_e1_20261213/calibration/library`。第一步成功时不需重建。旧提交的校准仍采用当时的启动方式，若启动失败或库未构建成功，不能把缺失或残缺的库视为校准命中。

[库读取与校验](../hcu_megatron/features_manager/nonuniform/nonuniform_recovery_engine.py#L83)按模型指纹和[设备环境摘要](../Megatron-LM/megatron/core/recovery_decision/calibration.py#L26)查找，校验版本、所需分区及计算拟合。端口、Git 提交和工作树绝对路径均不参与键。保持模型、镜像、HSA_OVERRIDE_GFX_VERSION、DTK_VERSION、TORCH_COMPILE_DISABLE、通信范围、序列长度 2048 和 microbatch size 1 一致。正式模式仍要求命中真实库。

在本地用 268371c 的采集格式生成 7 次合成 E1 记录并按原流程建库。更换目录、主机名和端口后，baseline32、prod32、prod64、两项 pin-resihp 和 pin-top1 六次 require 检查均命中同一库，库文件摘要不变。逐个改变上述三个环境变量时均拒绝。这是兼容性验证，实际库内容仍由集群启动校验。

[启动器](../experiments/e2e_eval/store_launch.py)给每次尝试单独分配监听。实际端口通过独立 TCP 连接交给各节点，端点 JSON 仅供审计和退出核验。每个正式用例核对 `attempts/0/rendezvous.json` 的实际主机和端口，以及 `node-*.cleanup.json` 的 exited。首节点另需 released 为 true 且 port 与审计记录一致。校准和探针若用新控制器，分布式步骤在各自日志旁写入 `日志名.rdzv.json` 和 `日志名.节点名.cleanup.json`。任何一步无法确认退出时，控制器中止后续步骤。若中止，请先检查对应回执和节点日志，勿按共享账号、公共端口或作业号批量清理。

启动阶段的 TCPStore 改动与[恢复后 WORLD 评估](soft_eval_v2_world_assessment.md)分开。此次没有改变 WORLD 后端、训练组、恢复时钟和提交条件。

## 计分与归因

- 沿用原始 fault_start 至 recovery_commit 的单卡单调时钟。故障 rank 13，在第 2 步提交后注入，第 3 步按正常分配完成一次全局更新，credit=1。第 4 步是首个普通步，稳态取第 5、6、7 步。无故障取 3、4、5。32 卡按 32 个样本算 Q，64 卡按 64 个算。固定 ResiHP 切分时 rank 15 闲置，仍然提交 32 个样本。
- [报告程序](../scripts/pinresihp_report.py)用同一时钟拆检测、决策、WORLD、旧子组并发 abort 和 join、建组其余部分、传输、未单独计时的工作、恢复步、步后至提交。多笔传输按并集计时。分段和必须等于原 wall，保留实际计时 rank。不开 profile 或额外同步，因此 GPU 尾部可能在步后段。峰值用故障前重置至首个普通步的跨卡 max_allocated，另列整个阶段峰值。误差为 100 × (预测 / 实测 − 1)%。实际 net 与 R 同口径。未获得有效测量时不输出成功结论。
- 发生状态重建的卡检查 recovery_state_release。恢复提交后立即查看旧存储弱引用，逐卡记录 live_old_only_storage_bytes。只计仍存活且未由新状态使用的存储，另列清理前后 allocated 和 reserved。需要完整覆盖重建卡且所有类型均为 0 才可确认。状态清理和 empty_cache 在恢复步开始前，耗时计入 wall。旧 B7 数据的扣减只用于生成待验证的先验。
- 先比较 prod32 与同库固定布局，再比较相同切分的 16/16 和最优分配，最后才与 ResiHP 复现版对照。固定布局快于自由搜索说明选择有改进空间。若同布局等分仍有差距，需继续检查运行时、跨布局同步和通信。不能凭 6.6 ms 的预测差认定最优。两种固定布局和 D 均不参与拟合。详见[重算表](soft_eval_v2_pinresihp.md)、[验收目标](soft_eval_v2_batch5.md)。

## 单独测量 32 卡 donor

268371c 实际交回的标定未成功，应使用[修正后重跑的库](soft_eval_v2_calibration_plan.md)。仅在重跑确认成功后，从同一干净工作树执行

```bash
df -h /public/home/qianyj1
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_prod32_donor_20261213 --only prod32 --calibration-root /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_e1_retry_20261213/calibration/library --overlap off --donor-report --build-missing-index --checked-run
```

只跑一次 8b、32 卡、rank 13 单卡故障。生产默认参数不变，TORCH_COMPILE_DISABLE=1、timing level 0、nu_profile 关闭。显式选择 `--donor-report` 后在 spec 中记录观测选择，计入 config_id。该选项不训练额外步骤，未开启时不安装[观测器](../experiments/e2e_eval/donor_observer.py)。训练参数、故障时刻、切分、提交与 workload_id 均不变。

[报告](../scripts/prod32_measurements.py)随 prod32.tar.gz 归档，位置是 `prod32/auto/soft-8b-single_gpu-r0/measurements/donor_report.json`。使用同目录的 measurements.json 与 events.jsonl，不改原始测量。

- `R_s = max(0, R_wall_s − G_rec_samples / Q_post_samples_per_s)`。只使用原计时卡的故障至恢复提交 wall。验证第 3 步完整提交后，G_rec 是一次全局 32 个样本。Q_post 是 32 除以第 5–7 步的平均提交间隔，闲置卡不会改变分子。结果与原 net_s 核对。不得按 donor 数重复抵扣。
- `donor_ranks` 只列实际发送状态的健康卡。其余健康卡在 `healthy_non_senders`。逐卡 `by_rank` 中的 `phases_s` 拆出检测、决策、WORLD、建组、abort 及等待、状态搬运、其余、恢复步和步后提交。每卡分段和回到该卡 local_wall_s。状态搬运统计实际有工作的传输区间并集，包含等待。不能把不同卡的最大值相加。
- `grad_sync.recovery_gpu_wait_s` 是第 3 步已有梯度同步依赖对本卡当前计算流暴露的等待。另给出同卡第 5–7 步均值 `steady_gpu_wait_s` 和有符号差 `delta_gpu_wait_s`。它们是步内观测，不能再加到 wall 上。涉及主机发射间隙、排队、RCCL 及重分片，无法单独推导等待受损副本到达的纯空闲时间。
- 观测器只在目标步记录设备事件，不增加设备同步和集合通信。按事件依赖去重，训练结束时查询已完成的时间戳。主机调用耗时和 GPU 完成阶段单列，后者可与等待重叠。缺少数据保留 null 并标记证据不全。观测本身有额外事件开销，不从实测 wall 扣减。

## 生产报告中的 C5 对照

prod32、prod64 各自的 `auto/comparison.json` 读取[原始补跑基准](../scripts/c5_retry_6c434ec.json)。`c5_comparison.metrics` 每项给出 `c5_s`、`prod_s`、`delta_s`，差值为生产减 C5。

- `last_group_end_s` 从 rank 0 的 fault_start 到所有活动卡最晚的 training_groups_end，按 wall_ns 计算，另列最慢卡。该跨机差值只用于对照，不加入单卡分段和。
- `recovery_step_s`、`step_end_to_commit_s`、`wall_s` 用 rank 0 单调时钟。步后段截至 commit，wall 截至稍后的 recovery_commit。
- `steady_step_s` 对照 C5 原窗口第 10–14 步和生产第 5–7 步。`c5_aligned_window` 给出与生产相对故障步数一致的 C5 第 6–8 步，`c5_aligned_step_s` 及 `aligned_step_delta_s` 单列这组对照。
- `c5_comparison.by_rank` 覆盖本次所有活动卡。逐卡看 `iterator_present`、`iterator_reused`、`restore_end_to_log_s`、`c5_restore_end_to_log_s` 和 `gap_delta_s`，并检查 `step_end_to_log_s`、`training_log_s` 和 `total_s`。旧运行闲置的卡缺少对照，差值留空。检查 `slowest_gap_rank` 以及原健康边界卡，防止广播等待或同步耗时转移到其他位置。
- 新路径从恢复步起使用长期迭代器，restore 在 NORMAL 路径直接返回原对象。保留相同测量边界，两个时间段等恢复提交后才写入事件，不加 GPU 同步，不开 profile。缺卡、重复、时序无效或替换迭代器均不能通过验收。

## 36 GiB 的历史与提交前的等待

git 历史可追至 eef6ac3，引入[固定环境](../experiments/e2e_eval/config.py)及[启动预分配](../hcu_megatron/training/initialize.py)。每份 2³⁰ 个 FP32 元素，36 时分配 9 份后删除引用、重置峰值，没有设置 allocator 硬上限。该提交从集群导入，之前为什么取 36 没有可核实的记录。fa70f21 才在[恢复引擎](../hcu_megatron/features_manager/nonuniform/nonuniform_recovery_engine.py)把这个值用作候选的额外上界。当前取硬件预算与 36 GiB 的较小值，乘 0.85，通常为 30.6 GiB。原 B7 固定诊断跳过候选选择，52.2 GiB 的实际高水位与这个软件上界并不矛盾。保留原数值，其他系统不改动。

旧路径的[数据迭代器](../Megatron-LM/megatron/training/training.py)保存源 DataLoader，num_workers=2 时启用 persistent_workers。旧健康贡献者的临时迭代器在 restore 返回后被赋值替换，若最后一个引用消失，PyTorch 多进程迭代器析构会进入 _shutdown_workers 并 join。之后还会读 loss_scale.item()。B7 中 rank 16、28 的 2.327、2.361 s 空档与此位置相容。[C5 补跑](soft_eval_v2_batch5_timing.md)同两卡分别为 2.492、2.674 s。现有补跑的 restore span 在返回时结束，training_log 内的调用跟踪无法单独证明赋值时发生了 join。需对照 C5 的两段空档与同步证据，不能把全部时间直接归因于 worker 超时。新路径从恢复步起复用永久分配的迭代器，不在恢复提交前替换。应复查 step_to_commit 和首个普通步，防止只移动等待位置。

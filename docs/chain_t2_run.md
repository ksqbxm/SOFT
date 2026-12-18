# SOFT 三规模主链运行单

在 zz-login02 的 tmux 会话进入本次提交的独立干净工作树。每项先运行 `df -h /public/home/qianyj1`，目标盘剩余不足 30 GB 时停止。只在现有分配内起 step，`check_idle.py` 实测通过后启动。每条 srun 从 /dev/null 读取。中断时在当前前台控制器按 Ctrl+C，只回收本次子进程，禁止取消共享作业。保留全部已有目录。

使用 `python3 -B scripts/chain_suite.py N --commit HEAD_FULL`，N 替换为下表序号，HEAD_FULL 替换为本次发布的 40 位提交号。每项可独立输入作业号，或加 `--jobid` 明确指定。控制器验证干净 HEAD、预演、执行、分阶段检查 SHA-256。无检查点，所有目录新建。前两条主链完成后无需释放 32 节点分配，下一组和 T5 可沿用。

## 恢复显存与两节点验证

恢复统一预留 10 GiB 分配器外占用，容量按 63.984375 GiB，另留 1 GiB。标定来源是历史场景，不能把单次快照解释为所有布局的硬上界。稳态仍用 30.6 GiB，Q、R、J 及注入规则不变。重新生成 T3 表，旧表不可混用。worst_fault_index 指稳态最紧事件，worst_recovery_fault_index 指恢复预测峰值事件。

| 卡数 | 外部预留 GiB | 恢复上限 GiB | 历史依据 |
|---:|---:|---:|---|
|16|10|52.984|2a29498 双节点冒烟，TP4 PP2，最高 7.557|
|64|10|52.984|2a29498 的 split64 在提交时最高 7.457，另一次 flex 消融约 28.24|
|128|10|52.984|2a29498 A-11 前 11 次恢复的 7491 条边界快照中最高 7.751953，旧版部分 OOM 快照达 32.456|
|256|10|52.984|8e4e1f3 A-11 前 17 次恢复及无故障前缀共 23,119 条快照，最高 7.705。第 18 次建组未采到现场|

有界搬运的安装总预算按每参数 24.82 B 向上取整到字节，已含迁移目标。依据为 2a29498 两节点冒烟的 15 个重建卡次中，整次恢复 allocated 峰值与本卡目标参数量之比最高 24.81693 B。该值只覆盖已测样本。搬运、新旧状态和稳态仍按各阶段独立核算并取最大值。

表内 recovery_profile 记录来源和波大小。每次事件的 hbm_layout 记录源和目标布局指纹、活动卡、DP、单卡最多多卡组数（不含 WORLD）和最多跨节点搬运 peer 数。缺少同规模逐布局配对数据时沿用该规模预留，不从四个历史点推导每组的固定开销。用 t0 和链的 measurements/events.jsonl 中 recovery_hbm 逐卡交叉验证。按同卡同时刻的 capacity − free − reserved 计算，不能拿峰值相减。若实测外部占用加预测恢复峰值再加 1 GiB 超过容量，暂停放大规模，复核对应布局。

同提交先跑 ①，确认两次恢复和 SMOKE OK 后再扩大。冒烟用 8 层、hidden 5120、FFN 17408、40 头、TP4 PP2、GBS256。链式模式下每卡每波最多 32 MiB 网络载荷，逐波等待设备完成、回填后才开下一波。NU_RECOVERY_SYNC_WAVES=0 仅关闭旧的全局 Store 对齐。recovery_waves 记录已排空波数、临时打包峰值、SELF 复用量与剩余源键数。仅重建卡退役旧训练状态，最后一个阶段排空后其剩余源键数应为 0。搬运等待仍计入恢复时间。

## 64 卡 split 对照

在同一干净工作树先检查磁盘和冒烟结果，再执行以下命令。将 RUN_ROOT 替换为 e2e_runs 下不存在的新目录。控制器在同一组 8 台机器上依次以 NU_DISABLE_SPLIT_GROUP=1 和 0 各跑 20 步 t0，无故障、无检查点。预计 18–25 分钟。正式链保持 1。

```bash
df -h /public/home/qianyj1
python3 -B scripts/batch4_cluster.py RUN_ROOT --only split64 --world-size 64 --checked-run --build-missing-index --exclude-nodes a14r4n15
```

核验 RUN_ROOT 下的 split64.tar.gz 及同名 .sha256。split64/comparison.json 的 training_ready 与 commit 分别对应训练就绪和提交第 20 步。正差表示启用 split 后节省显存。检查 WORLD 绑定和实际 split_group 调用，防止只改了环境变量。无故障结果只能说明初始布局，不能直接下调 128 或 256 卡恢复预留。

## 跨作业拼节点

在 zz-login02 开一个专用 tmux 会话。进入干净工作树后再执行第二段。把 HEAD_FULL 换成完整提交号，J1 和 J2 换成明确获准使用的作业号。省略作业参数会提示输入逗号分隔的清单。

```bash
tmux new-session -s soft-pool
```

```bash
df -h /public/home/qianyj1
export LAUNCH_BACKEND=torchrun
python3 -B scripts/chain_suite.py 1 --commit HEAD_FULL --jobids J1,J2 --exclude-nodes a14r4n15 --split-smoke
```

① 选择跨作业冒烟或普通冒烟之一。两者共用本提交的冒烟输出名。跨作业冒烟要求两个不同作业各提供一个空闲节点，即使一个作业可以取满也强制拆分。选定节点后，先在正式镜像和相同的 NU 环境中启动两个作业各 1 个 step，每节点 8 卡。16 个 rank 分别以 `rank + 1` 填满 1 MiB FP32 张量，用 NCCL 做一次 WORLD 求和，再由两台机器各自的本地 0 号卡（全局 rank 0 和 8）做一次子组求和。每个参与者逐元素校验，预期值分别为 136 和 10。终端的 `max_ms` 为参与卡中最慢的耗时，计时前后同步设备，包含首次集合通信可能触发的懒初始化，不含验值。逐卡结果和耗时见包内 `smoke/gpu/summary.json`。

确认 GPU 探针、容器清理和端口释放成功后，才在同一对节点上运行原有的训练及两次恢复。两次启动各自要求 10 秒内两台主机确认同一 TCP 端点。核对 `ENDPOINT OK`、`Verified cross-job smoke` 和归档校验后的 `SMOKE OK`，以及 `smoke/gpu/nccl.log.provenance.json` 与 `smoke/run/provenance.json` 中相同的节点和对应作业。若失败，保留失败包及现场的 `smoke/gpu/nccl.log`。普通单作业冒烟不增加这项探针。

② 至 ⑧ 仍用下表的 N。按优先级填写任意个普通数字作业号，如 `--jobids J1,J2,J3`。单作业沿用 `--jobid J1`，两项互斥。控制器只查询这些作业，在每个合格作业内运行 check_idle.py，先选首个单独够用的作业，否则按优先级拼够不同的 TRUE_IDLE 节点。全局按主机名升序编号，物理 rank 等于节点序号乘 8 加本机卡号。每个作业内各起一个训练 step，传入同一个完整的节点表、attempt 和 TCP 会合端点。预检和 CPU 辅助命令各有独立 step，T3 只用一个节点。

调度器默认排除 `a14r4n15`（Docker 启动失败）、`a12r3n06`（检测到外部负载）、`f14r1n01` 和 `f14r1n02`（第 12 次恢复故障待排查）。显式节点清单和 t0 复用均遵守此限制。用 `--exclude-nodes` 可再指定逗号分隔的确切主机名。

## 启动前显存检查

t0、参考链、冒烟、主链和消融在既有 check_idle 和宿主机 hy-smi 检查通过后，所有训练进程先经同一个 TCPStore 汇合。加载 Megatron 前每张卡按 capacity − reserved − free 实测一次。读数不完整或任一卡严格超过 10 GiB，整次启动停止。登录节点打印问题节点和逐卡读数。此时不会创建训练组或提交训练步。

在 measurements/events.jsonl 查看 hbm_preflight。每节点本地 0 号卡附带宿主机在容器启动前采集的 KFD 进程显存或 SMI 进程表，无法采集则标为 unavailable。KFD GPU ID 不是本地卡号。启动通过后若出现新增外部负载，仍按运行期告警处理。

## 恢复建组现场

生产链仍禁用 split，训练计时器和重叠保持关闭。运行 ① 后先核查 `measurements/events.jsonl`。同一进程按 rank、pid、iteration、sequence 排序。每代在 `recovery_begin` 记录退役前现场，`groups_begin` 记录子组注册前现场，`groups_created` 每注册 8 组采一次，`groups_registered` 覆盖尾数。注册数是全局调用数，只有本 rank 参与的多卡组会进入 `groups_warming`。每次惰性初始化前记录逻辑成员和本地预热序号，`groups_ready` 记录全部完成。每代新状态装好后、恢复步开始前再取一次 `training_ready`。采样不插入集合通信或 GPU 同步，耗时照实计入。

`recovery_hbm` 中的 `live_comm_count` 按本进程 RCCL 日志的地址统计 Init COMPLETE 后尚未 Abort/Destroy COMPLETE 的通信器。`pending_comm_count` 另计已开始但未完成的初始化。`live_pg_count` 是 ProcessGroupNCCL 初始化次数减进入析构次数。两者都不以 Python 注册表是否清空为依据，也不能当作驱动句柄的直接读数。原生日志可能有刷新延迟，标记缺失或对不上时对应计数为 null 并附 `count_error`。对比各代同一阶段、同一进程的计数及成员数量，不能把布局变化当成泄漏。

`training_ready` 和 `groups_ready` 的外部占用超过 `external_budget_bytes` 时打印 WARNING，记录 `external_budget_exceeded=true`，训练继续。失败时优先取 `phase=recovery_error` 的快照。若 HIP 查询也失败，查看 `recovery_hbm_error` 中的剩余读数及错误。原异常继续向上传递。进程被硬终止时只能用最后一条成功快照，须报告它距失败的时差。故障包中的 `failure_excerpt.json` 优先保留 CUDA 分配失败和 IB 报错。另请保留同期宿主机内核、IB 端口计数器和 HCU 健康日志。

控制器保留所有节点的 `check_idle.py` 实测结果，在优先复用上次节点和分配 rank 之前剔除指定主机，每条链重新选节点时沿用同一名单。终端的 `excluded_idle` 和 `preflight/pool.json` 内的 `probes` 记录各作业实际剔除的空闲节点，`exclude_nodes` 记录请求名单。剩余节点不足时在创建本次运行目录前停止。此选项不会启动额外容器探测未知故障。

时间门槛逐次检查。单次预估分钟数为单作业冒烟 15、跨作业冒烟 17、t0 12、64/128 卡参考链 30/45、T3 15、64/128/256 卡每条链 30/45/75、T5 55。各参与作业必须 RUNNING 且剩余时间至少为本次预估加 30 分钟。可用 `--estimate-minutes 80 --margin-minutes 40` 覆盖，按单条运行生效。组合阶段请另外预留连续运行总时长。主链第二条启动前重新选节点和核验时间，不锁定作业。初选节点不足时不占用新的阶段目录。训练前分作业再查 hy-smi、RUNNING、剩余时间和节点归属。

- 节点可用时优先沿用同规模 t0 和同批上一条链的主机。比较物理主机集合，不把单纯的作业号变化计为换机。报告的 `placement` 记录节点列表、`changed_from_t0` 与 `changed_from_previous`。缺少比较对象时为 null。每次的 `provenance.json` 包含每个节点的 jobid、step_id、node_rank、remaining_s 和退出码。Slurm 无时间上限时 remaining_s 为 null。T3 的辅助 step 明细保存在 `steps.json`。
- 查看本次运行的 `preflight/pool.json` 获取作业筛选证据。第二条链的探测记录放在相应序列子目录。主机回执仅用于归属和退出校验，TCP 端点交换不依赖共享文件的可见性。
- tmux 中按 Ctrl+B 再按 D 可离开。需中止时回到对应会话，前台按一次 Ctrl+C 并等待清理。异常退出只向仍在运行且通过本次启动标识、节点、作业、数字 step 回执校验的兄弟 step 发出 `scancel J.S`。缺少可信归属时只停止自己的本地 srun 进程。逐节点按唯一标签清理容器并核验退出，主节点还须确认 TCPStore 端口释放。缺回执时停止，禁止取消整个共享作业。

## 分阶段运行

默认根目录为 `/public/home/qianyj1/harry/lxh/e2e_runs`。需要已有的 `soft_chain_20261214_p1/node0-check/verified.json`、`soft_chain_sync14_8cbd981/sync14/library` 和只读样本 `soft_samples_14b_s1234_n192000_v1`。表中 H 是提交号前七位，W 是卡数，前缀 P 表示 `soft_chain_wW_H`。

| N | 分配 | 顺序 | 输出 | 预估 |
|---|---|---|---|---|
| 1 | 2 节点 | 8 层、GBS256 冒烟，两次恢复后确认控制面应答及汇总 | soft_chain_smoke_H | 跨作业 11–17 分钟，含新增的 1–2 分钟 |
| 2 | 8 节点 | 64 卡 t0 → 92 步参考链 → CPU T3 → A-11-w64 → B-11-w64 | P_t0、P_ref、P_t3、P_main | 65–90 分钟 |
| 3 | 16 节点 | 128 卡 t0 → 164 步参考链 → CPU T3 → A-11-w128 → B-11-w128 | P_t0、P_ref、P_t3、P_main | 100–145 分钟 |
| 4 | 32 节点 | 256 卡 20 步 t0 | P_t0 | 7–12 分钟 |
| 5 | 1 节点纯 CPU | 256 卡四条路径并行，均为 600 秒 | P_t3 | 5–15 分钟 |
| 6 | 32 节点 | A-11 → B-11 | P_g1 | 约 2 小时 |
| 7 | 32 节点 | A-22 → A-33 | P_g2 | 约 2 小时 |
| 8（可选） | 32 节点 | T5，A-11 前四项，每 600 秒一次 | P_t5 | 46–55 分钟 |

新冒烟沿用受控的第一次重排。10 秒内完成 TCP 端点交换，验证两次退出及 rank 0 停车、应答。正式路径读取本提交和本规模 t0 的 `dp_sync.json`，验签后只用离线决策，在线重算仅观察。T5 读取 A-11/600 的前四项，无在线重算。每条链按 [v2 随机流](handoff_faults_v2.md) 选择当前训练卡。学习率与参考链对齐见[训练合同](handoff_gbs1024.md)。

## 交接与续跑

- t0 及参考链各回传其目录下的 `t0-14b.tar.gz` 或 `reference-14b.tar.gz` 和对应校验文件。M1、同步标定与布局均在 t0 包内。参考链逐步 loss 在 `reference.json` 的 `intervals` 中。
- T3 与 T5 使用根目录下同名的 `.tar.gz` 和 `.tar.gz.sha256`。主链每条完成后立即在组目录生成独立同名包与摘要。包含测量和汇总，失败时附对应 rank 错误片段。无需传原始大日志。
- 每条链可运行 `python3 -B experiments/e2e_eval/chain_report.py RUN` 复算。详见[测量字段与计费](e2e_chain_schema.md)。
- 如某组中途停止，进入同一工作树使用 `scripts/chain_run.py main`，传入原规模的 `--world-size W --paths ROOT/P_t3/report --smoke ROOT/soft_chain_smoke_H`，另选未存在的 `--output soft_chain_新名称`。用 `--only 序列名` 单跑，或指定原组的 `--group 1` 或 `--group 2` 并加 `--resume-from ROOT/P_g1` 或 `--resume-from ROOT/P_g2`。小规模续跑省略组号。ROOT 为上面的绝对根目录。只跳过通过提交号、样本、表、逐卡记录与归档摘要复验的完整链。

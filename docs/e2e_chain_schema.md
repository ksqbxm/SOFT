# 链式分段测量 v1

## 交接与验收

每条连续训练路径只对应一个目录。交接 `chain_summary.json` 和完整的 `measurements/`，另附对应的冻结故障序列。原始大日志保留在运行目录。失败时另外附上报错 rank 的日志片段。所有秒数以秒为单位，CV 和故障比例为小数，显存为字节，时钟为进程内单调时钟。

在 SOFT 工作树根目录执行下面的 CPU 命令。第一条构造 16 卡、2 次故障的合成证据，第二条校验回传的单条路径目录。自测故意设置第 2 次在线决策不同，并触发一次 CV 延长。它没有运行训练。可在 `--self-test` 后加一个尚不存在的目录保存夹具。

```bash
python3 -B experiments/e2e_eval/chain_report.py --self-test
python3 -B experiments/e2e_eval/chain_report.py RUN
```

两节点冒烟在 GPU 启动前单独检查和编译 helpers。随包交付 `run/attempts/0/rendezvous.json`。首节点监听 TCPStore 端口 0 后，按每次尝试的唯一参数生成四个候选控制端口，绑定冲突时按序重试。其余节点用 TCP 确认本次身份、接收实际端口并回执。JSON 仅为事后证据，不参与端点发现。冒烟要求 `transport=tcp`，`received_s` 中节点 0 和 1 均齐全且各自不超过 10 秒，首节点的 `all_ack_s` 同样不超过 10 秒。首节点的接收时间包含 TCPStore 监听建立耗时。计时从各 agent 完成导入进入端点交换开始，不含容器启动。正式主链再次校验此记录、缓存摘要和冒烟提交。

SOFT 在 `measurements/` 下保留如下复算材料。

| 文件 | 内容 |
| --- | --- |
| `events.jsonl` | 原始逐卡记录，按 rank 文件合并。跨卡的行顺序没有时间含义。每行有 rank、clock_id、attempt 和 event。 |
| `decision_table.json` | T3 决策表，含冻结事件、初始布局、校准摘要和各次预测值。 |
| `shared_samples.json` | 共享缓存目录、cache.json 摘要和期望逐批摘要。 |
| `online/K.json` | 第 K 次故障的后台在线重算和实际执行的离线布局。T5 只测量，不生成此文件。 |

校验器先检查汇总字段和公式，再对 SOFT 使用上述材料从头复算，并要求与汇总一致。解析失败、缺失证据、OOM、跳步、样本不符、时间或峰值异常均不得算作成功。不会补零或跳过失败后继续生成测量。除明确注明为 SOFT 专用的底层证据外，比较系统沿用以下时间、单位、样本和恢复损失定义，各自标明策略、控制面及可用的诊断字段。

历史 GBS128 链沿用原先 5–10 个稳态步的校验规则。下文的窗口定义用于本轮 GBS256、512、1024 和 16 卡冒烟。

## 汇总与时间轴

| 字段 | 语义 |
| --- | --- |
| `schema_version`、`system`、`model`、`sequence_id` | 版本 1、系统、模型和故障序列。 |
| `fault_injection` | SOFT 的注入协议。命中活动卡时 `active=timer_signal_then_communication_safe_point_exit`，即定时信号 + 通信安全点退出。`mid_collective_kill=false` 表明不模拟 RCCL 集合通信中途被强杀。仅命中闲置卡时 `idle_only=timer_signal_only`。`synthetic=true` 表示 CPU 合成证据。 |
| `world_size`、`gbs`、`mtti_s`、`budget_gib` | 初始卡数、全局批量、决策间隔先验及稳态显存预算。物理 rank 始终等于 8 × node_index + local_gpu，故障卡不修复。 |
| `initial_layout` | 每个 replica 有 replica_id、num_microbatches 和 stages。每段含 tp_size、物理 ranks 和左闭右开 layers 区间。每个副本覆盖全部层，MBS 1 时所有副本 microbatch 之和等于 GBS。 |
| `sequence_sha256`、`calibration_digest`、`table_sha256`、`cache_sha256` | 序列、标定、路径和共享样本标识。SOFT 的标定和决策表用排序键的规范 JSON 摘要，缓存取 cache.json 文件的 SHA-256。缩小版先验冒烟实验没有标定摘要。 |
| `clock_rank`、`clock_id` | 选末次事件后仍活动的最小物理 rank，要求从第一步至末步使用同一进程时钟。禁止用不同卡的时间戳相减。 |
| `t0`、`steps`、`faults` | 初始 20 步统计、按提交顺序排列的所有步、按事件顺序排列的故障记录。 |
| `status`、`planned_faults`、`failed_fault_index`、`failure_reason`、`errors` | 正常为 ok，失败为 failed 或 oom。故障编号从 1 开始，启动失败或无法定位时为 null。失败保留已核实的完整步和已收集的原始记录。 |
| `total_samples`、`total_wall_s` | 所有已核实提交的样本数之和，及首步开始至末次已核实提交的时长，含恢复和等待。失败时仅为已验证前缀。没有完整步时墙钟为空。 |

旧版 SOFT v1 汇总没有 `fault_injection`。校验器按相同协议在内存中补充该说明，逐项核对复算结果，不回写原文件。

`steps[]` 的 `iteration` 从 1 开始，`start_s` 和 `end_s` 为训练就绪或上次提交至本次提交，差值为 `duration_s`。不附加跨卡计时屏障。每步保留 `loss_by_rank`，`loss` 取报告 lm loss 的最小物理 rank（`loss_rank`），`loss_agrees` 标识所有已观测值是否相等。

`sample_start` 从零开始计算逻辑消费量，`cache_start` 为它对 192000 取模的结果，`samples` 为本步提交量。64、128、256 卡正式 GBS 依次为 256、512、1024，冒烟 GBS 256。零基步 s 内第 i 条的缓存 ID 是 `(s × GBS + i) mod 192000`。预取、故障前未提交的前缀和重算不推进消费量。按布局中的副本顺序连接每个首段 TP0 的见证，逐条验证 ID，按 128 行缓存块验证内容，保存整个有序批次的 `batch_sha256`。256 卡第 188 步的批内回绕必须保序。第 20 步的 `chain_t0_verified` 覆盖20 × GBS 条。离线校验覆盖所有已提交步，包括恢复步。详见[四仓交接](handoff_gbs1024.md)。

`spec.json` 的 `execution_contract_digest` 覆盖完整 `contract`，含 `padded_vocab_size=152576`、`initial_layout` 和按物理 rank 索引的 `rank_mapping`。每项是零基数组 `[replica_id, stage_id, tp_rank]`，非活动卡为 null。初始与逐事件映射同时写入表和汇总，从每卡的 `rank_location` 与有效词表复核。跨策略布局比较用 `layout.json` 和 `rank_mapping.json`，工作负载摘要单独保存。只有物理 rank 0 受保护。闲置不可逆，若 0 退出训练，`measurements/control_plane.json` 需证实同一 PID 在停车与链结束时分别应答。

新链的 `dp_sync` 来自本规模独立 t0 的 DP2、DP4 或 DP8 标定。DP 暴露估计为最重卡 FP32 梯度字节乘 `2(n−1)/n` 再除以带宽。`dp_gradient` 保留峰值、均值和最重卡位置。T4 各规模的 `t0.dp_sync` 同时报告实测、预测及相对误差，沿用 DP8 带宽。全局均匀候选名为 `global_uniform_repair`。当没有保持原训练状态的 donor 时，donor 列表为空，等待为 null，状态传输仍照实计时。

新版步骤另存 `commit_wall_ns`、`learning_rate`、`active_count` 和 `idle_count`。时间间隔仍按同一个幸存者的单调时钟计算。无故障报告的逐步记录在 `intervals` 中。

## 每次故障

- `fault_index`、`failed_ranks`、`positions`、`active_victims`、`idle_victims`、`cumulative_lost`、`lost_fraction` 记录本次与累计的物理损失。`fault_stream_version=2` 使用[共享随机流](handoff_faults_v2.md)。按上一提交的训练布局和 `u` 算出 `target_ranks`，并记录 `active_count_before`。每张物理卡只计一次，`previously_failed_ranks` 不重复计入 `failed_ranks`。节点可有旧故障，最终丢卡按实际并集统计。
- `dp_before` 和 `dp` 分别表示故障前和恢复后的训练副本数。`min_copies` 是故障后、搬运前旧布局中每层 TP 分片的最少幸存份数。按 TP 宽度的最小公倍数细分分片。若 `zero_copies` 为真，报告 `coverage_gap`，停止该路径，不虚构后续映射。
- `iteration` 是该事件的首个提交步。`offset` 是冻结的步内比例，`reference_step_s` 是上一段稳态中位数。逻辑信号由本地定时器按二者乘积触发，保留 `injection_s` 和相对定时器开始的 `actual_offset_s`。命中活动卡时，SOFT 排空未提交的前反向前缀（`prefix_microbatches`）并通过通信安全点。`exit_ready_s` 是计时幸存者到达安全点后的观测时刻，不能据此推断故障进程实际退出时刻。`detect_s` 从定时信号计至决策开始，包含排空及安全点等待。
- `strategy`、`layout`、`active_ranks`、`idle_ranks`、`mtti_s`、`predicted_step_s` 和 T3 原始成本项随事件保存。SOFT 按表执行。`online` 保留在线重算的 elapsed、状态、在线布局和执行布局，`online_match` 按完整布局及成员和分配逐项比较。重算失败保留差异，不改变已经执行的路径。
- `phases` 含 `detect_s`、`abort_s`、`decide_s`、`world_rebuild_s`、`group_build_s`、`state_transfer_s`、`barrier_s`、`recovery_step_wall_s`。均取同一个幸存者，状态搬运指本卡可观测的传输。`barrier_s` 单列迁移后、恢复步前的活动组同步屏障，已含在恢复墙钟内，与注入安全点等待和恢复步内的 donor 梯度等待分开。在线重算不计入查表决策。`wall_minus_phase_sum_s` 为恢复墙钟减去这些阶段之和，可能含未标记时间或阶段重叠，保留符号。
- `donor_wait_by_rank_s` 为各实际 donor 的梯度同步 GPU 暴露时间，`donor_grad_wait_s` 取最大值。包含同步本身的通信，属于恢复步内的诊断子区间，不另加到墙钟。没有 donor 时为 null。
- `contaminated` 表示本次故障到下一次故障前有卡触发外部显存超限。`contaminated_nodes` 为去重排序的触发主机名，`max_outside_allocator_bytes` 为窗口内所有卡的最大分配器外占用，无读数时为 `null`。按 `recovery_hbm` 的 `external_budget_exceeded` 判定，缺少标志时按当次记录或决策表的预留值严格比较。首故障若紧接第 20 步，也计入该步的提交快照。标记仅供分析筛选，不中止训练或修改计时。
- `capacity_bytes` 是各卡实测硬件容量。SOFT 14B 在搜索和放行时要求各事件的 `predicted_recovery_peak_bytes` 不超过 `recovery_limit_bytes`，该值取 16 卡冒烟容量下限减 `recovery_margin_bytes`（1 GiB）。训练入口和汇总还要按实际容量扣除同一余量复核，稳态预测距 30.6 GiB 至少 1 GiB。`t0.peak` 以及每次事件的 `recovery_peak`、`aftershock_peak`、`steady_peak` 分别覆盖初始窗口、事件首步、后两步和稳态。按每次提交重置分配器计数器。每窗含 `by_rank` 中所有活动卡的 allocated_bytes、reserved_bytes 以及 `max_allocated_bytes`、`allocated_rank`、`max_reserved_bytes`、`reserved_rank`。并列取最小物理 rank。

## T4 规模扫描与 T5 实时间隔

两项沿用主链的共享缓存、GBS 1024、每步证据和恢复计费。每项单独生成一个压缩包和同名 `.sha256`。包内每条路径的 `run/` 含 `chain_summary.json` 与 `measurements/`。

- 历史 T4（本轮不运行）依次使用同一 32 节点列表的前 8、16、32 个节点，TP4×PP8，DP2、4、8。三个初始布局每副本分别分配 512、256、128 个 microbatch。每个规模独立从第 1 条样本开始，首次故障均取冻结 A-11 第 1 个事件（节点 4、本地卡 2、rank 34），保留原偏移，丢卡比例按各自规模计算。控制器用主链的 sync14 库、600 秒 MTTI 和 30.6 GiB 为三个规模分别生成并核验决策表，再逐个测量。
- T5 在 256 卡上读取已验证的 A-11/600 表的前四项，逐项核对 `v2/A-11-short.json`。表中的代价列沿用主链，`source_table_sha256` 保存源表摘要。不额外算预测，`online` 和 `online_match` 均为 null。
- T5 顶层 `interval_s=600`。以第 20 步提交时刻为起点，目标 `scheduled_injection_s` 为起点加上故障编号乘 600 秒。中间持续训练，恢复也占用这段时间。计时幸存者在距目标不超过一个实测参考步时通知所有活动卡选定下一步。冻结 `offset` 仍决定未提交前缀的 microbatch 数，定时器按墙钟目标触发。实际触发由 `injection_s` 给出，`actual_interval_s` 是相邻两次信号的时间差（第一次相对起点），`injection_error_s` 是实际减目标。步长抖动或调度可能导致晚到，原样保留，后续目标不顺延。安全点退出和检测时间口径不变。
- T5 的前 20 步和各事件的 6 至 9 步统计窗口与主链相同。首个故障前和各窗口结束后至下一次故障之间的普通步均进入 `steps`、总样本和总墙钟，事件的 `extra_steps` 记录窗口结束后的普通步数。`steady_peak` 覆盖该事件第 4 步至下一次故障前的全部步。最后一次故障完成统计窗口即结束。若达到 1,500 步仍未完成，保留失败证据。缓存按上述规则循环。

## 窗口和计费

`windows.raw_steps_s` 保存完整原始步长，`all`、`from_2`、`from_4` 分别给出全窗口、第 2 至末步、第 4 至末步的 n、median_s、cv 和 samples_per_s。CV 使用总体标准差除以均值，吞吐用 GBS 除以中位数。t0 以第 4 至 20 步为稳态。每次事件从恢复提交步重新编号。第 2、3 步为余波，保留但不用于稳态估计。第 4 至 6 步先取 3 步，若 CV 大于 3% 则每次增加 1 步至达标或满 6 步，`cv_extended` 和 `high_cv` 分别标明是否延长、最终是否仍超限。正常两次注入相隔 6 个提交步，延长时按实际步数顺延。

`t_k` 保存最终 3 至 6 步的原始时间，`observed_step_s` 为中位数。恢复成本使用实测吞吐，保持以下原始量。

```text
Q_post          = GBS / observed_step_s
R_wall_s        = 事件首个有效提交的 end_s − injection_s
G_rec           = 该次提交实际核实的有效样本数
R_eq_base_s     = max(0, R_wall_s − G_rec / Q_post)
aftershock_s    = 之后两个提交的 duration_s
aftershock_excess_s[i] = max(0, aftershock_s[i] − observed_step_s)
R_eq_s          = R_eq_base_s + sum(aftershock_excess_s)
```

只有旧物理序列可能命中纯闲置卡。若所有目标卡本来已闲置，仍记录一次 `idle_only` 事件和同样的统计窗口。事件首步为普通提交，计入总样本量。此时只记录定时信号，`exit_ready_s` 在普通步提交后采集，无进程退出。没有恢复过程，因此恢复阶段、G_rec 和恢复损失均为零。窗口中的普通波动仍保留，计费时不作为故障余波。

## 主链逐故障预测对账

在 CPU 上运行 `python3 -B experiments/e2e_eval/chain_cost_report.py --out NEW_DIR RUN1 RUN2`。每个输入是含 `measurements/` 的 run 目录，或单独的 `chain_summary.json`。前者还从逐卡事件重算并校验，后者只检查摘要的自洽性。输出 `report.md` 和每次故障一行的 `faults.csv`。新目录必须不存在。原始证据和放行时的提交号不变。

- `predicted_R_s` 读取当次实际执行的离线表。WORLD、abort、训练建组和搬运分别对照 `world_s`、`abort_s`、`init_s` 和 `transfer_s`。预测原始合计还加恢复步和通用附加项 `extra_s`，减去 `overlap_s` 和 `credit_s`，最后取非负值。常规恢复假设首步与预测稳态步一样长。没有单独预测的阶段仅展示实测值。
- `first_excess_s` 为恢复计算开始至提交的 `recovery_step_wall_s` 减实测稳态中位数。保留正负号。首个提交间隔还含故障前工作和恢复准备，不能代替恢复计算时间。`unattributed_s` 为 wall 减八段之和。建组已经扣除 abort，donor 等待属于首步内部。实测 `R_eq_s` 仍按上式计算。
- `discarded_timer_s` 从故障计时器启动到信号，`discarded_since_commit_s` 从上次提交到信号，后者还包含启动计时器前的开销。两者是同一段工作的不同起点，均不计入 R。信号到安全点已进入检测时间。`prefix_plus_R_eq_s` 另列从上次提交计的作废时间加等效损失，便于核对完整间隔。只命中闲置卡时作废和计费均为零。
- R 和 tₖ 的秒数误差为预测减实测，百分比以实测为分母，分母为零时留空。

### 64 卡连续恢复修复后的分段

退役在 WORLD 替换之前完成。按同一幸存者的单调时钟，`abort_s` 包含摘除旧组、abort、join、显式后端 shutdown 和本地清理，`world_rebuild_s` 包含旧 WORLD 销毁、Store 等待及新 WORLD 建连，`group_build_s` 从 WORLD 完成计至训练组就绪，包含串行预热。三个区间不重叠，建组时间不再减去 abort。历史包按当时已记录的独立分量读取。预测 init_s 使用串行建组模型，跳过未预热的单卡组。实际初次使用若触发延迟初始化，耗时归入其发生的阶段。恢复损失公式和提交边界保持不变。

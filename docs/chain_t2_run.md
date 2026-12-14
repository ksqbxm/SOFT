# SOFT 14B TP4×PP8 链式实验

在 zz-login02 的干净工作树内使用同一提交。开始前执行 `df -h /public/home/qianyj1`，确认 e2e_runs 所在盘至少有 200 GB 空闲。只使用已有分配，在提示时输入自己的分配编号。控制器执行 check_idle.py，srun 的 stdin 连接 /dev/null。只起 step，不取消共享作业。中断用当前前台控制器的 Ctrl+C，必要时只终止已确认属于本次的子进程或 step。原目录全部保留。

默认使用 /public/home/qianyj1/harry/lxh/e2e_runs 下的共享样本、soft_chain_20261214_p1/node0-check/verified.json 和 soft_chain_sync14_8cbd981/sync14/library。下列示例使用新的输出名。每项结束核对同名 .tar.gz.sha256。CPU 自测可单独运行。

## ① 两节点冒烟，约 5–12 分钟

```bash
df -h /public/home/qianyj1
python3 -B experiments/e2e_eval/chain_report.py --self-test
python3 -B scripts/chain_run.py smoke --output soft_chain_smoke_gbs1024
```

自测为合成记录。集群冒烟用 8 层、TP4×PP2×DP2、GBS 256。20 步后依次注入 rank 7 和 10，冻结偏移 0.25 和 0.6。首次定向使用 3 个 TP4 单段副本，停车 rank 0，不声明定向事件最优。第二次恢复不召回。确认 10 秒内完成端点交换，查看 smoke/run/measurements/control_plane.json 的 PID、停车事件和最后应答，以及 smoke/run/chain_summary.json。安全点前缀保留致命数值检查并还原状态，不模拟集合通信中途强杀。

## ② t0，32 节点，约 7–12 分钟

```bash
df -h /public/home/qianyj1
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_t0_gbs1024 --only t0-14b --checked-run --build-missing-index
```

20 步，TP4×PP8×DP8，GBS1024。全重算、关闭编译、重叠、timer 和 profile。检查 t0-14b/SHA256SUMS，转发 m1.json、layout.json、rank_mapping.json 给 ckpt。实测 DP8 暴露见 dp_sync.json，旧 sync14 DP2 反推误差见 t0.json。暴露按 4–20 步中位数，用最大梯度字节乘 1.75 除以实测时间得到带宽，T4 的 DP2 和 DP4 只做验证。[四仓交接](handoff_gbs1024.md)

## ③ T3，单节点 CPU，预计 5–15 分钟

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py t3 --output soft_chain_fast_gbs1024 --library /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_sync14_8cbd981/sync14/library --dp-sync /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_t0_gbs1024/t0-14b/dp_sync.json
```

检查 report/summary.json 的 gate_ok、8 条路径、228 次事件和 report/comparisons.json。仅接受同提交、同缓存的 DP8 实测。全局候选从存活且尚在训练的卡中在节点内组 TP4，按物理位置紧凑放置或优先复用原层。枚举 PP4–16 和每种 PP 的所有正整数可用 DP，按段服务时间 min-max 切层，再用统一分配器选 microbatch。沿用 J、R、30.6 GiB 稳态预算和瞬时上限。放行另需稳态至少 1 GiB 余量，瞬时峰值低于或等于硬件减 1 GiB。上界包含与完整评分相同的普通 DP 同步时间。证明范围为当次有限模板池，触发安全上限须查看实际间隙。跨故障的累计效果需要逐路径比较，局部改进不能保证末次吞吐更高。

每条路径在 `report/summary.json` 的 `paths[]` 内报告三项预测比例。分母 Q₀ 为本路径初始无故障预测吞吐。从首个故障后开始，含仅命中闲置卡的事件和最后一个区间。B-11 按 18 次事件计，同一节点内同时失效的卡不拆开。路径不完整时三项均为 null。

- `mean_event_q_ratio` 为全部事件的 Q/Q₀ 算术平均。
- `mean_600s_q_ratio` 为每个区间固定 600 秒的时间加权平均，等权时与上一项相同。1200 秒决策路径也使用 600 秒比较窗口。
- `effective_600s_q_ratio` 单列扣除预测等效恢复损失后的估计，即 Σ[(Q/Q₀) × max(0, 600 − R)] / (600 × 事件数)。每次只扣一次 R，不改变评分或实测计费。未观测的余波不另估。

## ④ 主链，32 节点，每条约 1 小时

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py main --output soft_chain_main_gbs1024 --paths /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_fast_gbs1024/report --smoke /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_smoke_gbs1024
```

默认执行 A-11、A-22、A-33、B-11 的 600 秒表，仅当某序列的有序布局或 microbatch 路径有差异时增加其 1200 秒链。每条立即单独生成档案和校验值。加 `--only A-11` 单跑。差异链用例如 `--only A-22-1200`。中断后换新输出名并追加 `--resume-from /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_main_gbs1024`，可多次指定不同来源。复核表、提交、缓存、spec、原始记录、汇总及压缩包后生成对应 .resumed.json。只跳过完整链，失败链从头重测，包保留在原目录。线上有界搜索只留证据，实际执行离线表。每个恢复步后保留 2 个余波步、3–6 个稳态步。

## ⑤ T5，约 46–55 分钟。⑥ T4，约 42–60 分钟

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py t5 --output soft_chain_t5_gbs1024 --paths /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_fast_gbs1024/report
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py t4 --output soft_chain_t4_gbs1024 --paths /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_fast_gbs1024/report
```

④⑤⑥ 可连续使用同一份 32 节点分配。四条主链时合计预留 **6–7 小时**，每条分歧链再加约 1 小时。T5 用 A-11 前四次故障，20 步后起算每 600 秒一次。T4 用 64/128/256 卡各测 rank 34 单次故障，GBS 固定，规模越小每步越长。两项分别归档。每个 run 可用 `python3 -B experiments/e2e_eval/chain_report.py RUN` 独立复验。回传对应包及 SHA-256，若失败需包含错误卡日志片段。参见[字段和计费](e2e_chain_schema.md)。

## DP8 采集前的本地 CPU 对照

同一份 cal14 + sync14 库，文件 SHA-256 为 `e517c8eff0099a7a259cb916f9e700d926a70eb6e1eb6c582d66e572eac021e8`。用 `scripts.t3_fast._trace` 读冻结序列，分别调用 `chain_planner.replay("14b", 8, trace, mtti, 30.6, library, global_uniform=enabled)`，其余设置保持一致。两组都允许节点 0 上的卡退出训练，都不召回。旧 DP2 实测 0.275537 秒，单卡最大梯度 3694469120 B。按此估算带宽 13.408 GB/s。新布局最大 2432926720 B，平均 1847016960 B，DP2/4/8 暴露先验分别为 0.18145、0.27218、0.31754 秒。初始预测 Q₀ 为 77.923 样本每秒。这些值只用于对照，正式③必须加载②。

每行列出未加候选 → 加入候选，600 和 1200 秒分别重算，两个间隔逐事件布局相同。平均值对故障事件等权，含仅命中闲置卡的事件。

| 序列 | 最终活动卡 | 末次 Q/Q₀ | 平均 Q/Q₀ | 选中全局重排的事件 |
| --- | --- | --- | --- | --- |
| A-11 | 206 → 205 | 82.15% → 79.07% | 90.26% → 89.86% | 1 |
| A-22 | 212 → 208 | 84.35% → 83.04% | 91.18% → 91.49% | 1 |
| A-33 | 212 → 207 | 81.90% → 78.48% | 90.95% → 90.29% | 1 |
| B-11 | 216 → 195 | 83.46% → 82.01% | 92.77% → 94.18% | 1、3、17 |

16 条路径共 456 个事件，18 次只命中闲置卡，其余 438 次均在模板池内证明最优，最大间隙 0，未触发安全上限。显式 drop_replica 退役策略选中次数均为 0。四条新路径首次均选 TP4×PP7×DP9，252 卡。B-11 第 3 次改为 PP6×DP10，第 17 次改为 PP7×DP7，副本数一次减少 3，卡数降至 196，末次剩 195 卡。重排集中利用整组，在故障分散后也可能使更多卡永久闲置。跨事件比较须保留原有对照。当前评分未变，未使用未来故障信息。

### 首次全局重排的代价

原始 a4adffa 回放中，按事件等权或每个区间固定 600 秒，汇总全部事件得到开启 91.121%、关闭 91.106%，差值 +0.015 个百分点。按四个序列各占四分之一，差值 +0.167 个百分点。关闭的最大优势是 A-33 的 0.656 个百分点，低于 2 个百分点阈值。主链保留全局候选。

首次故障后从 PP8×DP8 变为 PP7×DP9，TP 均为 4。9 个新副本全部重建。用原始参数分片定义和完整 build_migration_plan 复算，排除失败和已闲置的源卡。每元素按 BF16 权重、FP32 主权重和两个 FP32 Adam 状态合计 14 字节计。目标总状态 1861.793 GB，包含 TP 内复制参数。跨卡流量只计发送一次，同卡延用不产生跨卡载荷。以下均为预测值，GB 按十进制。

| 序列 | 故障 rank | 同卡 GB | 同节点跨卡 GB | 跨节点 GB | 跨卡合计 GB | 搬运秒数 | 预测 R 秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A-11、B-11 | 34 | 253.115 | 206.337 | 1402.342 | 1608.678 | 0.868 | 5.395 |
| A-22 | 197 | 206.866 | 214.428 | 1440.499 | 1654.927 | 0.682 | 5.209 |
| A-33 | 225 | 318.816 | 217.584 | 1325.394 | 1542.977 | 0.868 | 5.395 |

R 中 WORLD、abort、建组分别为 1.970、0.587、1.970 秒。正常恢复步计时与一步抵扣相等。搬运按 intra_replica 和 donor 两个阶段分别取最忙卡的单向耗时，再相加。阶段按目标副本归属划分，与节点内外划分不同。模型未实测这次 256 卡全局重排的网络争用，搬运时长宜视为瓶颈下界估计。

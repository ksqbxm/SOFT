# SOFT 14B 链式测量操作说明

在 zz-login02 的同一份干净工作树运行下面的命令。每次先执行 `df -h /public/home/qianyj1`。只有 e2e_runs 所在盘可用空间至少 200 GB 才能启动。控制器要求已有的分配编号，调用 check_idle.py 后只启动自己的 step。目录名称均相对于 `/public/home/qianyj1/harry/lxh/e2e_runs`，不能复用。只停止自己启动的 step，不取消共享分配。

## 先验证程序

```bash
python3 -B experiments/e2e_eval/chain_report.py --self-test
```

合成样本应输出 37 个提交、2 次故障、第 2 次在线与离线路径不同。独立验证器会重算全部时间与样本证据。该命令无需显卡、数据集和外部标定。

## 两节点实跑

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py smoke --output soft_chain_t2_smoke_v1
```

先在无设备的容器检查 CPU 导入，再以先验生成缩小版决策表。控制器渲染 GPU 参数到 smoke/preview.json，随后在 16 卡上跑一次连续训练，保留 14B 的隐藏维度和词表，缩为 8 层、TP4×PP2×DP2。20 步后依次注入 rank 13 和 10，偏移 0.25、0.6，通常 36 步，CV 超限最多 46 步。两次都按表使用受损副本的非均匀布局。查看 smoke/run/chain_summary.json 和 smoke.tar.gz.sha256。此路径只验证执行与证据。

故障前未提交的前缀直接执行调度器。它在两次正常训练迭代之间使用 Megatron 的 DISABLED 模式，保留致命 NaN 和 Inf 检查，退出时还原重跑模式、统计计数和随机状态。按安全点退出的注入方式不变。汇总优先列出报告异常的 rank 和异常文本，并附上缺失的故障或提交证据。

## sync14 拟合后并行计算 T3

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py t3 --output soft_chain_t2_fast_v1
```

按提示输入拟合成功的 sync14/library 绝对目录，也可用 --library 指定。使用已有的 soft_chain_20261214_p1/node0-check/verified.json。只起单节点 CPU 步骤，预检后请求 8 个 CPU，4 个序列乘 2 档 MTTI，每条路径内按序展开，保持评估上限和决策公式。旧矩阵按路径串行，每条路径还依赖上次故障的目标布局。用 report/summary.json 对照各条 elapsed_s、evaluations、available_cpus、workers 和总 elapsed_s。15 分钟为目标，排队和节点负载会影响实测。报告含 228 次故障，B-11 为 18 个事件。对照 report/comparisons.json，1200 秒只供 CPU 比较。每个序列只执行 600 秒主链。实测库的同构 DP2 同步暴露时间对所有多副本候选等额计入，跨布局项只拟合额外暴露。详见 [同步分析和补测](sync14_overlap.md)。

稳态上限为 30.6 GiB，至少留出 1 GiB。恢复时每个存活 rank 检查旧状态、新装状态、迁移目标和通信缓冲。训练状态按每参数 18 字节、迁移目标按 14 字节。通信按分相搬运量保守累计，阶段 wait 完成后才构建新模型，取安装与搬运两阶段中较高的一项，加上仍存活的旧状态与迁移目标，最后与稳态取大值。离线采用 8cbd981 冒烟的 16 张卡最小容量 68,702,699,520 B，扣除 1 GiB 后为 62.984375 GiB。超限候选无法成为当前最优解，也不能剪掉后续的安全候选。逐事件记录 recovery_filtered 和 min_rejected_recovery_peak_bytes。训练入口还要逐卡比对实际容量并保留同样的余量。旧表需重算。这是分配量估计，不能保证避免工作区、碎片和分配器保留造成的 OOM。

## 正式四条路径

```bash
df -h /public/home/qianyj1
python3 -B scripts/chain_run.py main --output soft_chain_t2_main_v1 --paths ../e2e_runs/soft_chain_t2_fast_v1/report --smoke ../e2e_runs/soft_chain_t2_smoke_v1
```

入口复验同提交、同缓存的两节点报告，加载 T3 保存的 library 路径，核对摘要、冻结序列和显存门槛。256 卡，TP8×PP4×DP8，GBS128，seq2048，mbs1，全重算，关闭梯度重叠、编译、诊断计时器和 profile。使用新目录并加 --only A-11、A-22、A-33 或 B-11 可以单独跑。每条链使用独立的一次连续训练。A 系列通常 276 步，最多 436 步。B-11 通常 164 步，最多 254 步。

恢复前，幸存者对表项和源布局进行一致性检查。独立无设备子进程使用运行时参数结构和在线时限重算同一源布局，只输出对照。在线超时、失败或不一致不会改写目标。计费和时钟定义见 [数据协议](e2e_chain_schema.md)。当前恢复路径在进入恢复步前已有重建与同步屏障，不能把 donor 在该屏障的等待归到梯度同步。计时覆盖了该屏障，梯度等待取实际 donor 从开始收尾到第一次同步完成的流事件，含通信本身。

每条链结束后自动复算，单独输出 tar.gz 和 SHA-256。回传每条链的包和校验文件、T3 包和涉及的冻结故障 JSON。错误时保留已完成的前缀和 failure_excerpt.json，停止后续路径。要复核解包后的某条链，在工作树中运行 `python3 -B experiments/e2e_eval/chain_report.py 绝对路径/链名/run`。

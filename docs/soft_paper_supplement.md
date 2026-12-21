# SOFT 论文补充实验

在 zz-login02 的独立 tmux 会话中运行。每个入口从仓库根目录启动，检查完整 HEAD、干净工作树及 30 GB 可用空间。只输入本人获准使用的现有作业号，多个用英文逗号分隔。沿用 check_idle.py 和 Docker 探测。仅启动本次运行的 step，所有 srun 标准输入均为 /dev/null。Ctrl+C 交给前台控制器清理本次进程。如需手动处理，先核对本次 provenance 里的 job.step，只取消对应 step。保留所有实验目录。下文路径相对于 /public/home/qianyj1/harry/lxh/e2e_runs。

## 128 卡 116 步对照

固定交付版本 6caa821fc76af9ce5676acb56e34d890687d177f。用 16 节点，约 25 分钟，调度预留 30 + 30 分钟。工作树根目录执行

```bash
export LAUNCH_BACKEND=torchrun
unset NCCL_MAX_NCHANNELS
python3 -B scripts/loss116.py --commit 6caa821fc76af9ce5676acb56e34d890687d177f
```

新入口 loss116-14b 保留原 164 步参考链的学习率计划，初始 1e-5、余弦衰减、零预热、下限 1e-6。14B、TP4×PP8×DP4、GBS512、序列长 2048、全重算、seed 1234、attention 和 hidden dropout 均为 0.1。无故障，无检查点，梯度重叠、诊断和编译关闭。第 116 步结束，累计 59,392 条样本。输出 soft_chain_w128_6caa821_loss116 下的 loss116-14b.tar.gz、校验文件及 loss116-14b/reference.json。

默认从 soft_chain_w128_70ce16b_main/A-11-w128/run/chain_summary.json 比较。若旧归档只在本地，复制新 reference.json 后执行 CPU 命令，三个参数依次指向含原摘要的目录、含新 reference.json 的目录和全新输出目录。

```bash
python -B experiments/e2e_eval/compare_loss116.py --baseline A-11-w128/run --reference loss116-14b --output comparison
```

比较样本、批次摘要、学习率、完整末段报告和全局 FP32 Loss。原链主报告 rank 多次更换，依次为 28、24、0、5，切换发生在 21、39、45 步。前 20 步若有位型漂移，记录首个差异并停止后段比较。之后仅比较 16 个互不重叠的六步均值窗口，21–26、27–32 至 111–116，每窗以原链一次恢复提交开头。保留 steps.csv、windows.csv 与 comparison.json。差值为故障链减对照链，后段不设硬阈值。重排可改变 dropout 随机流与浮点归约顺序。

## 64 卡通信窗口强杀

使用本次经核对的强杀提交，以下三条命令的 FULL_SHA 均替换为该提交完整 SHA。每阶段成功后再进入下一阶段。禁止绕过探针。

```bash
export LAUNCH_BACKEND=torchrun
unset NCCL_MAX_NCHANNELS
python3 -B scripts/kill_chain.py smoke --commit FULL_SHA
python3 -B scripts/kill_chain.py prepare --commit FULL_SHA
python3 -B scripts/kill_chain.py main --commit FULL_SHA
```

1. smoke 用 2 节点，预算 20 分钟，另加 30 分钟作业余量。沿用缩小的 8 层 TP4×PP2、GBS256 测试布局。只打一次 TP，核验同机训练幸存者身份、rank 0 控制面、TCPStore、原地重建和提交。探针只跑一次，未能确认命中或恢复失败就停。禁止把探针算进 64 卡成功样本。
2. prepare 只在同提交同缓存的强杀探针通过后执行。沿用原 64 卡 DP2 证据的 SHA 白名单及共享缓存校验。若 5358fc6 的证据仍在，复用后只跑 CPU T3，预计 5–15 分钟。无可用文件时先采 64 卡 t0，另需约 10–12 分钟。已有文件未通过校验则停止。标定库沿用 soft_chain_sync14_8cbd981/sync14/library。表在 soft_chain_w64_短SHA_t3/report。
3. main 用 8 节点，预计每次 12–20 分钟，最多三次。按 60 + 30 分钟选节点。只用该版本离线表的 A-11-w64 前三个事件，保持 14B、TP4×PP8×DP2、GBS256、梯度重叠关闭。先跑 20 步，随后在第 21、27、33 步分别观察第一笔匹配的 TP 异步 AllReduce、PP 组内接收和 DP 梯度 AllReduce。保留原始流的 u 和偏移供核对，强杀触发由算子决定，不按偏移定时。每次确认命中后提交恢复步、两步余波及三个稳态步。即使 CV 偏高也按预注册六步节奏，保留 CV 标记。最后提交第 38 步。不开激活分片，无 AllGather 覆盖声明。

第 33 步只匹配 DP 同步组中首笔至少 20 MiB（20,971,520 字节）的异步梯度 AllReduce。目标和对端照常提交小张量，不把它们计入匹配序号。计划中的 `min_nbytes` 为门槛，回执中的 `operation.nbytes` 为实际选中的字节数，`ordinal=1` 表示第一笔符合门槛的通信。未找到合格通信或首次查询时已完成均记为 miss，不在同一步改选下一笔。命中仍须满足下文的证人判据。

目录为 soft_chain_kill16_短SHA 和 soft_chain_kill64_短SHA，各自同级有 .tar.gz 及 .tar.gz.sha256。回传两包及校验文件。保留 attempts.json、每次 attempt-N/run 中的 measurements/kill、chain_summary.json（成功链）、原始事件、T3 表和失败摘要。异常时先看 failure-*.json、event-*.json 和 failure_excerpt.json。所有尝试均计数，未执行的域单列。

### 监督与论文中应披露的限制

主链与 116 步对照由 torchrun agent 直接管理训练 worker。强杀实验保留 LAUNCH_BACKEND=torchrun、静态 TCPStore 及零重启设置，每 rank 增加一个不参与训练的监督者。它只启动一个训练子进程，只能对该子进程和预注册事件派发 SIGKILL。目标被回收后，监督者驻留至训练端完成。训练侧通过独立的 TCPStore 控制通道收通知，实验专用 TORCH_NCCL_ASYNC_ERROR_HANDLING=0，避免默认 watchdog 先终止幸存训练进程。两类实验都不修改 64/128 卡通道上限。该实验依赖监督者、控制网络和 store 存活，不能外推为直接启动的 torchrun 能容忍任意进程消失。

命中需要授权、进程身份、同一笔 Work 已入队、SIGKILL 成功且退出码为 -9。witness_version=2 使用计时起点 signal_s，即监督者发起 kill() 前的本机时间。论文按 witness.kind 分列证据，保留 after_signal_s 作为调用返回时间。两者之间的内核投递时刻未知。

- target_work_incomplete 表示目标查询开始于 kill() 返回之后，结果仍为未完成。late_peer 表示同一操作的必要对端直到返回后才进入，异机用通知之后的因果顺序判断。这两类优先，沿用旧版判据。
- target_pending_at_trigger 表示目标最后一次返回未完成的查询起点严格晚于 signal_s，且不晚于 after_signal_s。它只证明发起时未完成，不能声称返回后仍未完成。报告核对目标共享内存里的 last_pending_start_s，不加时间容差。两类均须完成同样的恢复提交和首稳态步验收。

对端在通知后、本地 abort 前对已提交的匹配 Work 查询一次，原始 peer_evidence 记录操作、提交时间、查询区间、合并收发标记及 pending / completed / query_error / not_sampled。若只有 entry_s，说明未取得 Work。对端 pending 只表明对端本地状态，尤其合并收发不能单独证明目标接收尚未完成。只有 abort、恢复成功或发起前的查询均不算命中。未取得证据时保留 uncertain，不延迟对端，不声称观察到设备内核实际在执行。

81c0750 的两节点 TP 冒烟中，rank 7 的 20 MiB AllReduce 最后一次未完成查询比发起晚 164.671 微秒，比返回早 6.900 微秒。旧版没有采对端 Work，且所有对端在发起前已进入。按新版投影属于发起时命中。原始结果仍记 uncertain，30.025 秒恢复提交不替代缺失的第 24 步回执。新提交须重新执行强杀冒烟。

每次在优化器更新前运行可作废的前反向过程。接到通知后停止新提交，异步中断旧组，主线程退出调度并等待 abort 完成，再 shutdown 旧子组，检查设备排空，清理梯度与未完成的同步状态，恢复随机数。检查参数和优化器张量版本、样本游标及重放批次。原有恢复路径使用上次提交对应的数据重新建立迭代器，重新规划并重建 WORLD。保持训练 PID 和启动时刻，主动退役的卡按表单列。若健康进程崩溃、设备不可继续使用、清理失败或恢复超时，本次实验失败。外部监督和控制器提供有界退出，不能保证当前 RCCL 版本一定能原地恢复。

目标监督者按同一时钟核查发出 SIGKILL 后 120 秒内收齐恢复提交，180 秒内收齐第一稳态提交。保留监督回执耗时。faults[k].kill 按幸存者本机时钟拆出通知、RCCL abort、旧组关闭、设备排空、决策、WORLD、建组、状态搬运、屏障和恢复步。信号到同宿主通知另列。跨节点不直接相减单调时间，R_wall 和 R_eq 点估计留空，分别以通知到提交和信号到收齐回执为界，按原公式扣减恢复信用并加两步余波。与主链比较时单列监督通知和回执成本。

### 未命中和失败

正式链只因 miss 或 uncertain 且安全收尾通过，才允许从相同初始化重新开始，最多首跑加两次重跑。未命中停止后续注入，若已强杀但命中不明，先核验恢复提交。第二次 PP 未命中时第三次 DP 记为未执行。每次固定版本、镜像、种子、数据、布局表、目标物理 rank、步号、算子选择及超时。节点变化逐次披露。不得补打单域、跨链拼接或挑选最快结果。首个整链通过即停，三次仍无完整命中则报告证据不足。真实失败优先，禁止通过重试冲销。

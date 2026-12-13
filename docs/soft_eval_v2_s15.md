# S15 · 无故障同步对账

## 正式决定与补跑

**SOFT、ckpt、ResiHP 和 Chameleon 的正式评测统一关闭跨副本梯度归约与反向计算的重叠。** [四方检查表](soft_eval_v2_handoff.md)说明如何核验。S15 诊断继续保留开关两组。生产与固定布局对照须关计时器、关 profile，另取正式窗口，不能使用本节时间代替。

- SOFT 取补跑 `s15(1).tar.gz`，SHA-256 为 `65e370866c03d8a1e7135d76f3249801d80dc218e36fe5d395d7aabf0f3509fe`，提交 `6c434ec`。ckpt 取原阶段 A 的 `s15.tar.gz`，SHA-256 为 `3a74d4b82a4aee834faba634d2c998f068298665deeadf9462716939f3ce944f`，提交 `8b1ab2e`。两处工作树均干净。原包中失败的 SOFT 运行未计入。
- 四次均为 32 卡 8b 无故障，TP4、PP4、DP2，9/9/9/9 层，GBS 32、MBS 1，FP32 梯度。已核对 rank 0 参数中 overlap_grad_reduce 的实值和 level 2、all。仅 SOFT 额外开启 nu_profile。每次均完成 20 步，状态 ok。各系统内部的 A/B 使用相同四节点，SOFT 与 ckpt 两组节点仅有一台相同。ckpt 诊断不写检查点。
- [原 smoke 解析器](../experiments/e2e_eval/parse_logs.py)选第 6–10 步。每组核查该窗口 32 卡共 160 条 commit，每步合并后的 32 个样本 ID、长度及内容摘要集合在四组之间一致。step 是 rank 0 的 commit_interval_s 均值，吞吐为 32 除以此值。Megatron elapsed 为 rank 31 原生日志同五步的均值，单独列出。

| 系统 | 重叠 | 第 6–10 步 commit 间隔 ms | step s | samples/s | Megatron elapsed s |
|---|---|---|---:|---:|---:|
| SOFT | 开 | 2747.074、2728.806、2737.391、2744.475、2741.114 | 2.739772 | 11.680 | 2.73948 |
| SOFT | 关 | 2268.237、2266.911、2263.924、2280.442、2281.469 | 2.272197 | 14.083 | 2.27200 |
| ckpt | 开 | 2369.450、2378.465、2378.222、2383.655、2376.808 | 2.377320 | 13.461 | 2.37732 |
| ckpt | 关 | 2145.595、2158.160、2146.974、2134.937、2149.242 | 2.146982 | 14.905 | 2.14682 |

SOFT 关重叠后每步缩短 **467.575 ms（17.07%）**，吞吐提高 20.58%。ckpt 缩短 230.339 ms（9.69%）。两边均关闭时，SOFT 比 ckpt 多 **125.215 ms（以 ckpt 为分母，5.83%）**。这是诊断环境下两次运行的差值，包含节点及 profile 差异。

### 本次末段逐卡对照

取 rank 31 输出的各卡 timer 表，按卡对五步求均值，单位 ms。每行先列末段八张卡各自的 backward-compute，最后三列为这八卡的均值。

| 系统 | 重叠 | rank 12 / 13 / 14 / 15 | rank 28 / 29 / 30 / 31 | backward-compute | all-grads-sync | forward-backward |
|---|---|---|---|---:|---:|---:|
| SOFT | 开 | 1239.43 / 1241.60 / 1243.78 / 1240.46 | 1273.08 / 1272.04 / 1273.18 / 1276.91 | 1257.56 | 0.87 | 2616.97 |
| SOFT | 关 | 1067.24 / 1061.55 / 1065.45 / 1065.87 | 1060.12 / 1064.62 / 1064.61 / 1067.33 | 1064.60 | 174.37 | 2147.79 |
| ckpt | 开 | 1158.87 / 1160.63 / 1161.13 / 1153.12 | 1142.30 / 1146.49 / 1141.55 / 1144.57 | 1151.08 | 0.06 | 2265.67 |
| ckpt | 关 | 1036.41 / 1030.97 / 1030.57 / 1032.95 | 1032.43 / 1035.42 / 1034.14 / 1034.23 | 1033.39 | 104.28 | 2036.86 |

SOFT 关闭重叠后，末段反向均值减约 193 ms，收尾同步增加约 174 ms，整个 forward-backward 仍缩短约 469 ms。两系统都关时末段 all-grads-sync 相差约 70 ms、反向相差约 31 ms。计时范围嵌套，跨卡还有等待和并行，不能将这些数字直接相加解释整步差值。单独同步时间接近零也不能证明通信被计算完全隐藏。

## 历史诊断 · 区分两次 SOFT 运行


本轮 `s15_nu_profile_32g_nofault.tar.gz` 的 SHA-256 为 `c89b0a070fc2ce82cdef544d807a3cdf4c9948c215f62f2935d9f42acdc40e7d`，provenance 指向 `73e562e`，工作区有改动。T1 和 T2 取自上一批 `s15_timers_and_ranks_20261212.tar.gz`。三次均取日志迭代 3–5，单位 ms。elapsed 取三个迭代值的均值，分项列取每步日志中各自的跨卡最大值再平均。原始 minmax 记录由 rank 31 打印，不能确定最大值来自哪张卡。

| 运行 | elapsed | forward-backward | forward-compute | backward-compute | all-grads-sync | optimizer |
|---|---:|---:|---:|---:|---:|---:|
| 新 S15 | 2537.47 | 2476.85 | 603.22 | 1256.23 | 1.27 | 46.67 |
| 历史 T1 | 2423.27 | 2368.08 | 610.38 | 1193.71 | 1.31 | 41.29 |
| 历史 T2 ckpt | 2103.10 | 2046.27 | 606.58 | 1045.12 | 104.59 | 42.08 |

原始 elapsed 行号依次为新包 961/972/983、T1 941/952/963、T2 654/672/690。新包比 T2 多 **434.37 ms**，历史 T1 比 T2 多 **320.17 ms**，新旧 SOFT 相差 114.20 ms。新包不能直接解释旧运行每一毫秒的去向。

- 三者均为 8b，TP4、PP4、DP2，9/9/9/9 层，GBS 32，每副本 16 个 microbatch，MBS 1，BF16、FP32 梯度，关编译，无激活重算。融合开关和打印的 overlap_p2p_comm=False 一致。全局每步 32 个样本的 ID、长度和摘要集合一致，副本内次序有别。
- SOFT 开梯度重叠，实际四段 DDP 桶数为 10/1/1/1。T2 关闭，桶数为 1/1/1/1。三者 Megatron timer 都是 level 2、minmax。SOFT 还开启 nu_profile，使用不同的调度和通信路径。新包的 NU_DISABLE_SPLIT_GROUP=0，历史 T1/T2 为 1。T2 另有两次约 50 秒的存盘，未把存盘本身列入该步时表。阶段 A 的 ckpt 对照不写检查点。
- 新 S15 末段前向均值 38.05 ms，与 T2 的前向最大值除以 16 接近，但 T2 没有旧版逐卡、逐 microbatch 证据，不能认定两边末段完全相同。T2 的 104.59 ms 是整个 all-grads-sync 范围，含 DDP 收尾和等待，不能视作一条纯网络调用的计时。

## 最后一次反向

profile 迭代 2/3/4 对应日志第 3/4/5 步。每段 8 卡 × 3 步。每卡每步先算前 15 个反向的均值和第 16 个的差，再跨卡、步平均。每条记录都核对了 16 个前向与 16 个后向的索引。单位 ms，段从 0 开始。

| 段 | 前向均值 | 反向前 15 | 末次反向 | 末次增量 | 窗口 duration 之和 | 窗口并集 | 最大 exposed_tail | 直接加 tail 的错误结果 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35.23 | 54.35 | 174.52 | 120.17 | 116.39 | | 41.52 | 298.19 |
| 1 | 31.70 | 52.49 | 136.39 | 83.90 | 94.04 | 81.39 | 81.65 | 791.23 |
| 2 | 31.76 | 52.59 | 181.69 | 129.11 | 146.65 | 127.05 | 127.30 | 1220.99 |
| 3 | 38.05 | 66.64 | 247.27 | 180.63 | 185.21 | 177.76 | 178.10 | 2176.10 |

第 2 段只取 TP leader 时，duration 之和是 181.51 ms。全段平均为 146.65 ms。同步流与前后处理流有重叠，不能直接把窗口耗时求和当作墙钟时间。第 1–3 段各自只有一个桶，所有窗口的 ready 事件相同。将每个窗口还原到相对 ready 的区间 `[tail − duration, tail]`，取区间并集即可消除重叠。第 0 段有多个 ready 原点，历史记录缺绝对时刻，留空。

**末段约 178 ms 的同步尾已包含在末次反向约 247 ms 中。** 第 2 段同样接近。不能把 180 ms 与 180−105 ms 再相加。两边的梯度同步都落在各自 forward-backward 范围内，位置不同。SOFT 的 1.27 ms 只是最后收尾。也不能把各段增量直接相加，或把余差指定为 50–100 ms P2P。新包有 2,376 条完整 reshard_window 和 216 条未闭合记录，且通信可能与其他工作重叠。需要按同一步、同一卡的计时重建关键路径。

## 调用链与等待

行号以阶段 A 的 `8b1ab2e` 为准。已与 `73e562e` 的关键路径对照，未提交的原始工作区差异无法还原。

1. [DDP 分桶](../Megatron-LM/megatron/core/distributed/distributed_data_parallel.py#L95)只给流水线首段保留常规分桶。非首段或禁用 bucketing 时只设一个桶。[1F1B 调度](../Megatron-LM/megatron/core/pipeline_parallel/schedules.py#L2353)和 [register_grad_ready](../Megatron-LM/megatron/core/distributed/param_and_grad_buffer.py#L837)让最后一个 microbatch 才触发整桶同步。因此第 1–3 段很难在更早的层反向期间发出同步。首段有十个桶，仍受静态窗口顺序和最晚就绪参数限制。
2. [非均匀 presync](../Megatron-LM/megatron/core/nonuniform_parallel.py#L2852)记录 ready，按顺序将可以执行的窗口交给独立的 pre、sync、post 流。内部忽略 DDP 传下来的 async_op，实际用 async_op=True 提交。关闭重叠改变 DDP 的触发位置与分桶，内部仍走同一套非均匀通信。均匀 TP4 没有跨宽度 AllToAll。
3. [all-reduce 后](../Megatron-LM/megatron/core/nonuniform_parallel.py#L3112)和[复制参数广播后](../Megatron-LM/megatron/core/nonuniform_parallel.py#L3447)均调用 work.wait()。日志中的 TORCH_NCCL_BLOCKING_WAIT=0。常规 GPU 路径上 wait 建立当前流对通信完成的依赖，不能由函数名推断主机阻塞时长。桶句柄和最终收尾还会调用 wait_event。只有调试用 paranoid 路径在这些通信阶段显式全设备同步。普通 presync 内未发现逐窗口 .item()。
4. [HCU 启动同步前](../hcu_megatron/core/distributed/param_and_grad_buffer.py#L128)打开了梯度检查。[check_grads](../Megatron-LM/megatron/core/distributed/param_and_grad_buffer.py#L331)求范数，再经 [rerun 校验](../Megatron-LM/megatron/core/rerun_state_machine.py#L604)判断设备标量，可能造成隐式主机等待。日志没有拆出这段时间，不能定量归因。
5. [backward-compute](../Megatron-LM/megatron/core/pipeline_parallel/schedules.py#L475)在开始与结束均调用 [Timer 的全设备同步](../Megatron-LM/megatron/core/timers.py#L152)。[stage_service 的结束事件](../Megatron-LM/megatron/core/nonuniform_parallel_p2p.py#L587)在此后才记录。[窗口记录](../Megatron-LM/megatron/core/nonuniform_parallel_profiling.py#L155)的 duration 为 dispatch 到 post，tail 为最晚 ready 到 post。诊断本身会改变原本可重叠的区间。不能把本次结论直接推广至正式关闭计时器的吞吐。

## 逐窗字节与 collective

原 profile 的 sync_window 只有计划数和时间。按各 TP leader 日志里的 FP32 参数名、每桶元素数和真实拓扑，使用 meta 张量调用[生产窗口规划器](../Megatron-LM/megatron/core/nonuniform_parallel.py#L1926)。所有 96 个卡步、1,776 个同步窗口的编号和 plan_count 都与回放一致。下表是逻辑操作数的字节数与调用数推断。线上实际线速流量、原生内核数未测。TP0 指组内 rank 0，其余三卡各自按“其余”列读取。AR 为两副本 all-reduce，广播为组内四卡 broadcast。每行适用于所有列出的单个窗口。

| 段 0/1/2 窗号 | 段 3 窗号 | 计划数 | TP0 每窗 AR | 其余每卡每窗 AR | 每卡参与广播 |
|---|---|---:|---|---|---|
| 0 | | 2 | 1 × 100,679,680 | 1 × 100,663,296 | 1 × 16,384 |
| | 1 | 3 | 1 × 100,696,064 | 1 × 100,663,296 | 2 × 16,384 |
| 1、3、…、15 | 2、4、…、16 | 7 | 1 × 92,308,480 | 50,331,648 + 41,943,040 两笔 | 2 × 16,384 + 2 × 512 |
| 2、4、…、16 | 3、5、…、17 | 1 | 1 × 100,663,296 | 1 × 100,663,296 | 0 |
| 17 | 18 | 6 | 1 × 92,292,096 | 50,331,648 + 41,943,040 两笔 | 16,384 + 2 × 512 |
| 仅段 0 的 18 | 0 | 1 | 1 × 622,854,144 | 1 × 622,854,144 | 0 |

每步每卡窗口数按段依次为 **19、18、18、19**。TP0 的 AR 数同窗口数，其他每卡为 28、27、27、28。各卡参与 TP 广播 36、36、36、37 次。每步 592 个卡窗，按实际通信组去重为 **404 次 AR 和 290 次广播**。每段每卡 36–37 笔广播合计仅 304,128–320,512 B。上限按全局逻辑参数而非本卡分片计，单个不可分的 embedding 或 head 可超过 512 MiB。

| 逻辑上限 | 每卡各段窗口 | 全局 AR | 全局广播 | 各段深度 2 槽缓冲 MiB |
|---|---|---:|---:|---|
| 512 MiB | 19/18/18/19 | 404 | 290 | 682/184/184/690 |
| 768 MiB | 10/9/9/10 | 260 | 290 | 778/368/368/778 |
| 1024 MiB | 10/9/9/10 | 260 | 290 | 778/368/368/778 |

若下一轮测窗口，优先单变量比较 512 与 768 MiB。768 MiB 每卡多用约 88–184 MiB 槽缓冲，较大的窗口也可能推迟首次就绪。把同窗的复制参数打包广播是另一项独立实验，需要核对通信顺序、梯度一致性和复制开销。没有调整默认值。

### 复现与验收

在仓库 CPU 环境运行，读取原始 tar，不解包。

```bash
python scripts/s15_sync_audit.py /path/to/s15_nu_profile_32g_nofault.tar.gz > s15_sync_audit.json
```

输出包含逐卡步、分段均值、三个 cap 的每窗 AR 与广播字节数组。历史 profile 使用日志第 3–5 步，与上方 S15 A/B 的第 6–10 步分开。正式配置使用 10/10/10/6 切分和 [atomic256 窗口](soft_eval_v2_resihp_holdout.md)。各系统诚实记录实际开关和同步时机，未获得正式测量时不填对应成绩。

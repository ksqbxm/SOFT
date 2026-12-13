# SOFT 评测 v2 · 第 1 批

正式实验分支为 `fix/soft-eval-v2`，基线为 `73e562e`。本批交付配置、启动校验和评测工具。集群上的校准建库、通信器探针和 S15 A/B 分别随第 2、3、4 批交付。

[第 4 批一键验证、产物清单及历史对账](soft_eval_v2_batch4.md)

## 新目录与启动条件

在共享文件系统中准备脚本，以原有 RUNNING 作业运行。所有命令从新的共享检出执行，所有 srun 继承脚本的空标准输入。输出位于仓库外，每次实验使用新目录。请保留作业用于后续实验，避免 scancel。

```bash
set -euo pipefail
exec </dev/null
export LAUNCH_BACKEND=torchrun
git fetch origin exp/eval-256-atomic fix/soft-eval-v2
git merge-base --is-ancestor a067df7 73e562e
git merge-base --is-ancestor 73e562e origin/fix/soft-eval-v2
git worktree add --detach "$RUNS/soft-eval-v2-src" origin/fix/soft-eval-v2
cd "$RUNS/soft-eval-v2-src"
df -BG "$RUNS"
```

先设置 `RUNS` 为共享输出父目录，并确认至少 200 GB 可用。上面的 fetch 在修复分支发布后执行。正式 atomic 启动器通过 `check_idle.py` 逐节点选择 TRUE_IDLE；磁盘、八卡和节点状态检查均须完成。容器内从仓库根运行：

```bash
export LAUNCH_BACKEND=torchrun
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q experiments/e2e_eval/tests tests/unit_tests/recovery_decision tests/unit_tests/recovery_semantics
python -m torch.distributed.run --standalone --nproc-per-node 8 -m pytest -q tests/unit_tests/nonuniform
```

## 生成、诊断与正式评测

[阶段 A 补跑](soft_eval_v2_retry.md)和[第 5 批验收记录](soft_eval_v2_batch5.md)列出新工作树、共享索引、建组默认值以及各档 D 的测量状态。原始 E1 的 TP1 拟合点不足，先看[精简提案](soft_eval_v2_calibration_plan.md)。旧夹具的 Δ 与候选排名按[重算结果](soft_eval_v2_batch5_q.md)核对。正式 32/64 卡使用下文 atomic256 入口。

`D` 是 256 卡参考间隔，实际启动参数 `--recovery-mtti-seconds` 等于 `D × 256/N`。D=1800 时，32 卡为 14400 s，64 卡为 7200 s。模型词表使用运行时 padding 后的维度（8b 为 152064），序列长度为 2048。每个 worker 在 tokenizer 初始化后按实际模型与硬件指纹读取 `experiments/e2e_eval/calibration/`。正式模式需要匹配的库；planner 的目标函数使用该间隔。本地验收使用 T1–T5 夹具，正式运行须另行建库。

```bash
cli=experiments/e2e_eval/eval.py
for n in 32 64; do
  python "$cli" generate --mode atomic256 --world-size "$n" --model 8b \
    --reference-mtti-seconds 1800 --output-dir "$RUNS/v2-${n}g"
  python "$cli" run --manifest "$RUNS/v2-${n}g/manifest.json" --dry-run
done
python "$cli" generate --mode smoke --world-size 32 --model 8b --case single_gpu --repeats 1 \
  --diagnostic --recovery-calibration-mode build --output-dir "$RUNS/v2-diag-32g"
```

正式运行前检查 dry-run 的环境与 train argv；归档每次运行的 `attempts/0/commands.json` 和 rank 0 启动日志。环境取 `TORCH_COMPILE_DISABLE=1`、`NU_RECOVERY_WAVE_MB=64`、`NU_RECOVERY_SYNC_WAVES=0`、`NU_DISABLE_SPLIT_GROUP=1`。正式 argv 的校准模式为 require，计时/profile 开关应为空。诊断作业用经实测空闲的节点，在独立目录运行 smoke manifest，并向 run 传入作业号和节点列表。

库和后续批次就绪后，先运行 32 卡 no_fault，再运行 32/64 卡 single_gpu。64 卡投影还需同环境、同切分的 64 卡 no_fault 参考。导入 ResiHP 与 Chameleon 前须有同配置 SOFT 的实测身份作对照。

```bash
python "$cli" run --manifest "$RUNS/v2-32g/manifest.json" --case no_fault
python "$cli" run --manifest "$RUNS/v2-32g/manifest.json" --case single_gpu
python "$cli" run --manifest "$RUNS/v2-64g/manifest.json" --case single_gpu
python "$cli" import-measurements --manifest "$RUNS/v2-32g/manifest.json" --input "$RESIHP_MEASUREMENT"
python "$cli" report --manifest "$RUNS/v2-32g/manifest.json" --manifest "$RUNS/v2-64g/manifest.json" \
  --output-dir "$RUNS/v2-tables" --no-plots
```

主表使用提交样本数除以整个观察窗口的秒数。第 3 步恢复提交位于故障 wall 的末尾；第 4 步按实测耗时计一次，第 5、6、7 步提供稳态估计。故障打到已闲置的物理 rank 时开销为零；后续无法从证据确定的 active rank 变化标为不可投影。检查 `simulation/results.json`、`weak_scaling.csv`、`recovery_phase_totals.csv` 和 `baseline_layout_exclusions.csv`。checkpoint 主表要求 ResiHP 的 `ckpt_restart` 实测，缺数标记 `missing_resihp_measurement`。Young 间隔以秒计算，除以故障前每步时间换算为步数，再乘半间隔及故障后每步时间计算回滚。固定 20 步只用于附录。

## 本地 CPU 对照

同一台 Windows 主机，Python 3.13，仓库外的 Python 依赖。两侧关闭 pytest 第三方插件自动加载并使用同一套用例。e2e、recovery_decision、recovery_semantics 通过数从 387 增至 391；两侧均有 4 个 recovery_wave_alignment 失败，都是注入异常后断言 received_payloads 非空。单独统计 e2e 与 planner 为 281 → 285 项通过。

本机缺少完整 HCU adaptor 的 GPU 依赖。对 nonuniform 的 10 个测试文件使用 `--noconftest` 与显式仓库/Megatron-LM PYTHONPATH，两侧分别有 223 / 224 项通过、30 项失败、1 项跳过，失败用例名逐项一致。该结果覆盖本地可执行路径；集群容器仍须通过前文的八卡测试。

## 历史日志核对

输入归档 `raw_ok_all_20261212.tar.gz`，SHA-256 为 `fd508604b24ab5c815d70ef239f16f868e943912f80967d6ddfbfd240c2a05dc`。从 `ws4-20261211-v2/{32g,64g}/soft-8b-single_gpu-r0` 各取一份副本到仓库外，再运行 `python experiments/e2e_eval/eval.py parse --run-dir <副本绝对路径>`。解析器会在副本下写 measurements。下面两条均为旧环境 32 MiB / 同步 wave，计时 rank 为 0，单位为秒。

| 阶段 | 32 卡 | 64 卡 |
|---|---:|---:|
| 检测 | 0.000111 | 0.000128 |
| Planner 搜索 | 0.027000 | 0.050000 |
| World、建组及旧 decide 的非搜索部分 | 19.544273 | 22.060798 |
| 状态传输 | 3.006236 | 3.065647 |
| 恢复步计算 | 16.106538 | 22.204655 |
| 未标记 | 9.101564 | 12.780682 |
| 故障至恢复提交 wall | 47.785722 | 60.161910 |

| 提交与投影 | 32 卡 | 64 卡 |
|---|---:|---:|
| 恢复提交计入的步数 | 1 | 1 |
| 故障后稳态步 | 3.209812 | 4.343528 |
| 净恢复开销（wall 扣除一次稳态步） | 44.575909 | 55.818383 |
| 恢复后首个普通步（第 4 步） | 151.405541 | 157.492510 |

旧日志的外层 decide 同时包含首次 world 通信、schema 交换与模型准备。由同一 rank 的内层搜索计时拆分，建组项为合并归属；日志无法进一步独立量出 RCCL 建连秒数。相交或跨时钟的区间保留原始证据并禁用堆叠。

### T1 · 关编译、64 MiB 异步传输

输入归档 `t1_soft32_64_raw.tar.gz`，SHA-256 为 `b9520097590c6e673942b593751a01b0ca6782488286b3dcff00ae9d7de5d999`。对两份 `t1_soft{32,64}/soft-8b-single_gpu-r0` 原始日志运行上文的 parse 命令，忽略随包提供的 measurements。两份解析状态均为 ok。spec、容器启动命令和 rank 0 配置回显一致，均为 `TORCH_COMPILE_DISABLE=1`、`WAVE_MB=64`、`SYNC_WAVES=0`。两份均记录为 73e562e 的 dirty 工作树。

| 阶段或提交指标（秒） | 32 卡 | 64 卡 |
|---|---:|---:|
| 检测 | 0.000141 | 0.000139 |
| Planner 搜索 | 0.027000 | 0.051000 |
| World、建组及旧 decide 的非搜索部分 | 19.050349 | 21.889337 |
| 状态传输 | 0.620408 | 0.627151 |
| 恢复步计算（第 3 步） | 5.963480 | 5.847248 |
| 未标记 | 8.835971 | 12.599573 |
| 阶段合计（舍入前求和） | 34.497349 | 41.014449 |
| 故障至恢复提交 wall | 34.497349 | 41.014449 |
| 故障后稳态步（第 5、6、7 步） | 3.450140 | 3.639203 |
| 净恢复开销（wall 扣除一次稳态步） | 31.047209 | 37.375246 |
| 恢复后首个普通步（第 4 步） | 3.755687 | 3.949365 |

同一幸存 rank 0 的故障到下一次提交包含一次恢复步。未标记时间为 wall 扣除五个互斥实测阶段后的余量。两例阶段和与原始时间戳之差均小于 1 ns。净开销保留两位小数后分别为 31.05 s 和 37.38 s。

相较旧配置，恢复步从 16.107 / 22.205 s 降至 5.963 / 5.847 s，分别缩短 10.143 / 16.357 s。第 4 步提交间隔也从 151.406 / 157.493 s 降到 3.756 / 3.949 s。这与关闭编译可减少首次执行开销的解释一致。启动配置还改变了 wave 大小和同步策略，且缺少仅切换编译开关的配对运行及分项编译计时，无法从这两组日志确定旧恢复步中有多少秒用于编译。

## 第 2 批 · Planner、MTTI 与校准

8b 的网格采样、独立 holdout、链路及建组探针、建库和校准命中检查见 [8b 校准操作说明](soft_eval_v2_calibration.md)。新硬件指纹包含编译开关。模型按各段 TP 读取首末段代价，区分节点内外链路，显存预测包含 1F1B 在途激活与 fp32 logits。没有驻留实测时，旧状态驻留比例以零作为先验。恢复传输按 BF16 参数、FP32 主副本和两个 FP32 动量共 14 B/参数计。world 建连按故障后存活数查表，恢复步按故障前活跃数查表。这两项查不到对应规模时使用先验。建组代价按实际成员数匹配探针，未采样的组取下一档，超过最大采样规模取最后一档；这部分仍需集群验准。

幸存 world 的 rank 0 运行有时限的搜索，广播选定布局和分配，其他 worker 校验布局摘要。候选须满足 node0 活卡保留、节点内 TP、故障及闲置 rank 均不作迁移源。线上单卡故障搜索默认 100 ms，多卡故障 450 ms，首次可行解优先，检查点之间的一次候选评估可跨过时限。日志中的 `recovery_candidate` 逐行记录 Q、净开销 R、J、Δ、校准来源、完整布局、microbatch、预测 step 和峰值。`recovery_search` 汇总计数、截断、剩余类别与选中布局。当前执行器在选出闲置卡时另建一次目标 world；单次建 world 和复用优化属于第 3 批。

### CPU 夹具复现

选中布局的各段 TP、层区间、两副本的分配和预测，以及按 J 排序的前五名见[第 2 批复核](soft_eval_v2_batch2_review.md)。

以下结果来自 T1–T5 启发的合成代价。8b、32 卡、故障 rank 13，源 Δ=1800 s，以下三项来自同一次搜索。microbatch 依目标副本顺序排列。峰值按十进制 GB 表示。

| 候选 | Q（samples/s） | R（s） | J（samples） | microbatch | 预测 step（s） | 预测峰值（GB） |
|---|---:|---:|---:|---|---:|---:|
| 缩 TP 并闲置余卡 | 13.0508 | 8.5789 | 23379.72 | 13 / 19 | 2.4520 | 27.011 |
| 重排副本 | 13.8303 | 9.0549 | 24769.54 | 15 / 17 | 2.3138 | 30.031 |
| 按代价重切（选中） | 14.3894 | 9.3956 | 25766.02 | 15 / 17 | 2.2239 | 38.538 |

全部 13 个可行候选可按下列命令重建。夹具的解析翻转阈值约为 Δ=8.20442 s；在其两侧各偏移 1% 时选中不同候选。回放只在输入日志实际记录的可行集合上重排。正式运行时须记录实际 Δ，若选中布局变化则独立实跑。

```bash
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
python tests/unit_tests/recovery_decision/test_calibrated_costs.py > "$RUNS/fixture-rank13.jsonl"
python scripts/sweep_recovery_mtti.py --candidate-log "$RUNS/fixture-rank13.jsonl" --world-size 32
python -m pytest -q -s tests/unit_tests/recovery_decision/test_search_budget.py
```

### 第 2 批本地核验

256 卡 CPU 测量使用正式拓扑、每层八种 Qwen 张量的元数据和测试代价。在预先合并好参数 schema 的 `decide_recovery` 入口，8b 单故障用时 0.119 s，评估 11 项后达到预算；14b 同节点双故障用时 0.206 s，评估 14 项并完成。计时包含候选生成、打分、选择和日志序列化。设备上的建连、跨 rank schema 交换和广播需要集群计时。并发测试中曾观察到一次 0.365 s 的单故障超时。重复执行时定位到首个候选的全代垃圾回收，并发现相同副本重复模拟。在线评分现在复用相同的模拟结果，并在评分期间暂缓自动垃圾回收，退出时恢复调用前状态。改后 8b 的 45 次串行决策为 101–129 ms，两进程交叠的 48 次为 102–165 ms；这些是本机 CPU 观察值。

32 卡夹具分别按 D=600、1800、7200 重新运行搜索，均选中表中的代价重切。

同一工作树的 e2e、recovery_decision、recovery_semantics 回归为 410 项通过、4 项失败。四项均为第 1 批已有的 wave 注入异常断言（submit、complete、set、wait）。最终 planner 与两个运行时适配测试文件合计 181 项通过。nonuniform 的 10 个 CPU 文件首轮为 227 项通过、31 项失败、1 项跳过；修正非首段层号和迁移源兼容性后按同一用例 ID 合并复测，最终为 230 项通过、28 项失败、1 项跳过。剩余失败均在第 1 批的失败名单内。与第 1 批相比，两项 planner 入口测试用固定 HBM 容量运行后在 CPU 上通过。校准精度和集群吞吐仍由实测验收。

后续 nonuniform 对比统一取每个提交的一次完整十文件运行并对齐 pytest node ID。上段的合并复测保留为历史记录。两侧单次重跑结果、6 个用例名称和硬件隔离控制实验见[第 2 批复核](soft_eval_v2_batch2_review.md)。

## 第 3 批准备

32 卡 T1 的恢复步与稳态步按相同边界比较，差额为 2.517053 s。C5 需给出步内首次集合通信的懒初始化、普通计算与等待分项，并独立核对步结束到提交的 2.822280 s。通信器复用及延后 abort 默认关闭。四种集群探针的执行和判定见[C5 验收与通信器探针](soft_eval_v2_recovery_probes.md)。

## 后续正式验收

| 项目 | 32 卡目标 | 64 卡目标 |
|---|---:|---:|
| 无故障 step，S15 修复前 / 后 | ≤2.32 / 2.11 s | ≤2.51 / 2.26 s |
| 故障后稳态 step | ≤2.43 s | ≤2.63 s |
| 恢复 net | ≤24 s | ≤28 s |
| 建组 / 未标记 | ≤10 / 5 s | ≤12 / 5 s |
| Q 误差（须校准命中） | ≤10% | ≤10% |

保留每个候选的 Q/R/J、选中布局、实际 microbatch、显存和首步证据。三档 D=600/1800/7200 分别报告；决策变化时另行实跑。R ±25%、峰值显存 ±15%、旧状态驻留及新配置性能均等待后续实测。

## 第 3 批复核与诊断

[布局敏感性](soft_eval_v2_layout_sensitivity.md)列出边界代价修正前后的排名。
[R 分项与逐卡恢复时间](soft_eval_v2_batch3_timing.md)给出按时钟闭合的证据与同布局误差门槛。
[C5 和 B7](soft_eval_v2_c5_b7.md)说明如何采集步后开销、原生首次通信以及第 2 批固定布局的实际显存。
[通信组用途、开关与并发探针](soft_eval_v2_group_construction.md)列出受损 rank 8 的 14 个通信器和实测判定方法。

### 第 3 批本地验收

| 单次 CPU 运行 | 结果 |
|---|---|
| 评测与恢复语义（含 Gloo、C5 和 B7） | 270 通过。默认开关的独立函数夹具已补齐。四种传输失败注入均验证实际 landing 拒绝不完整的 handle。 |
| recovery_decision 与校准 adapter | 174 通过，包含与其他套件重叠的 adapter。 |
| 固定十文件 nonuniform | 第 2 批 230 通过 / 28 失败 / 1 跳过。本批 231 通过 / 28 失败 / 1 跳过，310.99 s。两侧失败与跳过的用例 ID 完全一致。 |

唯一新增通过为 `test_old_holdout_residual_is_cleared_after_payload_cost_is_added`。首次完整 nonuniform 运行的四个额外失败来自 C2 已改变的边连接顺序。四例补上按轮次的配对及无冲突断言后，从头重跑十文件，最终结果仅取这一次 JUnit。B7 的固定布局环境变量已通过 generate → run --dry-run 验证进入 worker 容器命令。

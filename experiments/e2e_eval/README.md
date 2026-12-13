# SOFT 端到端实验

本分支默认使用 [四规模原子评测合同 v4](atomic256.md)。该文档包含 256 卡方案 C、32/64/128/256 卡 Weak Scaling 矩阵、外部测量导入和跨规模报告命令。以下内容适用于显式选择的历史 formal/smoke 协议。

## 历史 v3 协议

本目录实现[主实验计划](../../docs/e2e_eval/soft_e2e_eval_plan.md)。默认 128 卡（16 节点），同一入口支持 64 卡（8 节点）和 256 卡（32 节点）。每节点 8 张 Hygon DCU。两个本地方法为 SOFT 原生 planner 和普通 Megatron 同步 checkpoint 重启。Chameleon 与 ResiHP 只导入测量，不在这里启动或修改。

## 从分配到第一组结果

在集群共享挂载 `/public/home/qianyj1` 下放置本仓库和与之匹配的 `Megatron-LM`，确认节点可读指定镜像、Qwen3-8B tokenizer 和 Alpaca 的 `.bin/.idx`。宿主需 Python 3.10+、Slurm、Docker 和访问设备的权限。容器使用计划指定的 DTK 2610 / Python 3.12 镜像及 shca/eno1 环境。登录端需有分配好的 JOBID 和精确的 NODELIST。程序不申请作业、不 SSH、不拉取或修改基线仓库。生成文件含绝对路径，应在正式运行的共享文件系统上生成。

以下命令在仓库根目录执行。每组输出使用新的绝对目录，禁止放在 Git 工作区内。以下 smoke 只选择一个模型、一个故障和一个重复。

```bash
E=experiments/e2e_eval
OUT=/public/home/qianyj1/e2e_runs/paper128-smoke
python3 "$E/eval.py" generate --world-size 128 --mode smoke --model 14b \
  --case single_gpu --repeats 1 --output-dir "$OUT"

bash "$E/launch.sh" --manifest "$OUT/manifest.json" --method soft \
  --jobid "$JOBID" --nodelist "$NODELIST" --dry-run
bash "$E/launch.sh" --manifest "$OUT/manifest.json" \
  --jobid "$JOBID" --nodelist "$NODELIST"
```

dry-run 打印 srun、Docker、torchrun、训练 argv 和输出路径，不创建 run，不占用设备。缺少 scontrol 的开发机上用占位主机预览 torchrun，srun 保留输入的节点表达式。每个实验启动 Docker 前，通过同一 Slurm 分配在每个目标节点执行一次裸命令 `/opt/hyhal/bin/hy-smi`。按表头读取 0–7 号卡的 `VRAM%` 和 `HCU%`，全部为零才放行。任一卡繁忙、缺卡、重复卡、缺节点或探测失败都会以 `blocked` 非零退出。节点、卡号、两个百分比以及原表保存在运行目录的 `preflight/`。安检不计入恢复时间。已有 run 不覆盖。不同作业使用独立的输出目录。唯一支持的 `--port` 为默认值 0，dry-run 和 attempt.json 中的 0 表示请求动态分配。

[启动入口](store_launch.py)在每个独立用例、重试和 Ckpt 重启的首节点通过 TCPStore 监听端口 0，原子写入 `attempts/N/rendezvous.json`。其他节点等待完整的 host、nodes 和实际 port。保留首节点监听对象，在同一进程调用 torch.distributed.run.main，沿用固定节点 rank 和每节点 8 个训练进程。[PyTorch 2.13 静态代理](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py#L54-L71)使用 multi_tenant，[TCPServer](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/csrc/distributed/c10d/TCPStore.cpp#L51-L85)按实际监听端口复用同进程中的服务器。首个持有者不计入代理节点数。

节点启动器为本次 Docker 容器附加独立标签。退出时仅按该标签检查和停止遗留容器，确认带有该标签的容器均已删除。首节点在宿主机的 IPv4/IPv6 TCP 表检查实际端口已无 LISTEN，允许连接保留 TIME_WAIT。逐节点写入 `node-N.cleanup.json`。缺少退出回执、容器未退出、成功运行或故障重启缺失端口证据、端口仍在监听时不放行下一次启动。

正式矩阵按以下方式生成、分批启动和汇总。建议先检查 14b 无故障、单卡恢复和 checkpoint 加载，再补齐其余配置。省略 run 的方法/模型/case/repeat 过滤器会依次启动 manifest 中全部匹配项。每个 run 退出后启动器自动解析证据。只有 `ok` 或有证据的 `aborted` 才继续下一个 run。其他状态会停止本次批量启动，诊断见该 run 的 `measurements/measurements.json`。节点同步可见的外部路径需要为模型、优化器、RNG checkpoint、样本索引和逐 rank 日志预留空间。

```bash
OUT=/public/home/qianyj1/e2e_runs/paper128
python3 "$E/eval.py" generate --suite all --world-size 128 --mode formal \
  --repeats 3 --seed 1234 --fault-seed 1234 --output-dir "$OUT"
bash "$E/launch.sh" --manifest "$OUT/manifest.json" --method soft --model 14b \
  --case no_fault --repeat 0 --jobid "$JOBID" --nodelist "$NODELIST"
# 其余 run 用相同入口启动。以下循环仅用于对已有原始证据重新做解析。
for run in "$OUT"/{soft,ckpt_restart}-*; do
  [ -f "$run/spec.json" ] && python3 "$E/eval.py" parse --run-dir "$run"
done
python3 "$E/eval.py" simulate --manifest "$OUT/manifest.json"
python3 "$E/eval.py" report   --manifest "$OUT/manifest.json"
```

切换规模时设置 `--world-size 64|128|256`、新的输出目录、对应的 JOBID 和节点列表。仅 report 绘图需要 matplotlib，`--no-plots` 只导出数据。不要把 Windows 生成的 manifest 搬到 Linux 使用。

## 配置与进度边界

| 模型 | 层/隐藏宽度/FFN | heads/GQA/kv | 64 / 128 卡 TP×PP | DP 与 GBS（128 / 64 卡） | 256 卡 TP×PP×DP | 256 卡 GBS |
|---|---|---|---|---|---|---|
| 8b | 36/4096/12288 | 32/8/128 | 4×4 | 8×16=128 / 4×16=64 | 8×4×8 | 128 |
| 14b | 40/5120/17408 | 40/8/128 | 4×4 | 8×16=128 / 4×16=64 | 4×8×8 | 128 |
| 32b | 64/5120/25600 | 64/8/128 | 8×4 | 4×16=64 / 2×16=32 | 8×8×4 | 64 |

ResiHP 默认采用表中拓扑。Chameleon 用相同的工作负载、GBS 和物理故障序列，以 TP=1 选择通过显存验证的最小 PP，比较时保留实际切分。

256 卡 32b 的 formal `continuous4` 默认依次命中物理 rank 57、120、142、192。Ckpt-Restart 首次故障后有 3 个完整副本，GBS=64 不能被 3 整除，因此只保留编号最小的两个。随后训练 DP 从 2 减至 1，在第 22 步归零。第 30 步的故障未执行，Abort 后累计有效 token 持平。

采用 BF16、MBS=1、2048 序列长度、RoPE、QK LayerNorm、SwiGLU 和 RMSNorm。真实 tokenizer 和数据路径、完整训练参数、环境和容器选项可在 config.py 和 dry-run 中核对。14b 和 32b 固定使用 `full / uniform / 1`，逐个完整 Transformer 层重算。8b 关闭重算。启动器不设置 `expandable_segments:True`。恢复 wave 默认 64 MiB、同步 wave 默认关，生成时读取 `NU_RECOVERY_WAVE_MB` 和 `NU_RECOVERY_SYNC_WAVES`。

每个卡数、每种方法包含 12 个唯一模型/场景组合，默认 3 个重复。三模型均做 no_fault、single_gpu、continuous4；14b 另做同节点双卡、跨节点双卡及节点 8 个 worker 故障。单卡目标 13，同节点双卡 12/13，跨节点双卡 13/29，整节点 8–15。连续目标按固定 seed 在初始副本内轮转采样，物理编号由初始节点顺序×8+local rank 决定。配置中存有明确的故障序列，不针对外部布局更换目标。node0 不作为故障目标。SOFT 沿用自退语义；Ckpt 对目标 worker 注入 SIGKILL。此设计不模拟整机断电。

下表的故障步是注入前最后一个已提交步。Ckpt-Restart 的真机保存周期与论文投影周期独立。

| 场景 | formal 故障步 | formal 终点 | smoke 故障步 | smoke 终点 |
|---|---|---:|---|---:|
| no_fault | 无 | 8 | 无 | 20 |
| 四种单次故障 | 6 | 12 | 3 | 14 |
| continuous4 | 6、14、22、30 | 36 | 3、7、11、15 | 26 |

formal 每 4 步保存，smoke 每 2 步保存。按整套矩阵，每种本地方法每个重复的计划步数从 609 减为 204，减少 66.5%。启动、保存和恢复有固定耗时，实际墙钟降幅需在集群测量。

监督器保留物理 rank 身份，移除所有受损副本，选取能整除固定 GBS 的最大 DP，优先保留低编号完整副本。它记录完成的 tracker，在新 attempt 加载模型/优化器/调度器/RNG，核对加载 iteration 和 consumed samples。无完整副本时记录 aborted。落到已退出设备的 Ckpt 事件记录 no_active_target，不重新选目标。未证实成功的 SOFT 恢复不会填零。

## 测量、半模拟和证据

- `configs/<run_id>/` 存 spec、生产可读的 v2 layout 和非空故障配置。后两者用 JSON 序列化，生产 YAML 读取器直接接受。run 目录保存源码版本、规范、各次 attempt 的物理映射、命令、退出码、控制器日志、各 rank 原生日志与事件。checkpoint、数据缓存、校准资料全部留在外部目录。
- 监督器把最后一次 attempt、退出码、是否耗尽副本及重启历史写入 `execution.json`。解析器结合各 attempt 的物理映射、train-ready、应执行的故障、各存活 rank 的提交和最后一次提交后的 worker 结束标记判定状态。零退出码无法单独证明训练完成。无有效接续证据的故障不会被记为正常中止。损坏或缺字段的事件在 issues 中列出文件和行号。
- 同一进程的第一步从 train-ready 计到 training_log 完成，其余步从前次提交计到此次提交。单独计时同步保存并从提交间隔扣除。正式模式每段排除恢复提交、重放和跳步，跳过前两个普通提交，取余下最后 3–5 步的算术平均。少于 3 步即缺测。单故障 SOFT 在第 7 步提交恢复，稳态通常使用第 3–6 步和第 10–12 步。每段实际步号见 `window_iterations`，峰值证据仍在故障步加 2 核验。SOFT 从同一存活进程的故障注入计到首个有效恢复提交。Ckpt 的停顿由持续运行的监督器计到新一代 train-ready，后续重放单列。监督器以 0.1 秒间隔轮询共享文件。
- 训练数据集随样本携带索引。输入流水线阶段的前向传播实际调用 `next()` 时，记录样本 ID、有效 loss-mask 计数和 tokens/labels/mask 的 SHA-256，随本 rank 本步的 optimizer 提交写入 JSONL。只预取、未提交的数据不产生样本证据。解析器按 attempt 和逻辑步检查完整 GBS、无重复的连续 ID 和各读取 rank 的顺序。重放还需逐样本匹配首次提交的内容，可跨 DP 重新分配。重放不增加逻辑高水位；无法证实的重放不报告回滚耗时。`evidence_identity` 保存实际输入文件指纹、模型参数及首 8 个样本的内容摘要。每次运行均启用相同的 CPU 观测。此校验针对本套件的单前缀、顺序采样及 MBS=1。
- `measurements/{measurements.json,events.jsonl,steps.csv}` 保存状态、估计所用窗口、原生决策和峰值、实际提交与来源。报告中按样本/s、序列位置/s 和有效 token/s 分列。投影的有效 token/s 使用各阶段实测窗口的每样本平均 loss-mask 计数，不声称未来每个样本被实跑。未取到有效 token 计数时留空。
- 单故障从故障时刻开始，窗口长 Δ。连续故障含初始无故障段和四个故障后区间，完整窗口始终是 5Δ。令 P 为实测恢复墙钟加投影回滚成本，T 为稳态计算步长。Ckpt-Restart 的主表固定采用论文周期 N=20，每次实际重启加 10 × 恢复后的 T，并将 C_save/20 摊入普通步。实测两步重放与原文 10 × 故障前 T 单独列示；空闲目标不产生回滚。恢复墙钟已含 checkpoint 加载。ResiHP 使用自身实际保存周期。若恢复已提交一步（q=1），首个新增提交在 P；若 q=0，首个在 P+T。后续每隔 T 提交一次，只计窗口内提交。成本表另列净恢复损失 max(0,wall−q×t)，不把它当作第二个计时起点。`document_formula` 列使用不含保存摊销的步长，两套口径共享这条时间线规则。不同 Δ 复用同一阶段的实测恢复成本。下一次故障落入未结束的恢复时标为无法投影。Abort 保留已有进度并在剩余窗口保持不变。缺测、OOM、failed 和 smoke 不计入吞吐均值。
- `simulation/` 包含逐次与汇总 CSV/JSON、卡数和显存阶段表、覆盖表、恢复/保存/加载/重放成本、累计进度和 SOFT 对各可用基线的加速比。汇总先逐重复计算，再给均值、样本标准差和 n。相对无故障取同一拓扑的独立 no_fault 1800 秒投影作分母。PNG/PDF 只对可用数值绘制；不为缺失实验绘制零柱。results.json 用 count 和 stride_s 紧凑保存规律提交序列；timeline.csv 展开。

### 新增指标的读取方式

- `measurements.json` 的 `steps` 和 `steps.csv` 按 attempt、逻辑步保留 loss、重放标记、GBS 校验和吞吐。三个系统的逐步吞吐均使用完整提交间隔 `commit_interval_s`，包含区间内的同步保存。`tokens_per_s` 的分子为 GBS × 序列长度，`effective_tokens_per_s` 的分子为实际 loss mask 计数。单卡指标再除以物理幸存卡数。稳态步长来自普通步的 `compute_s`，半模拟单独计费保存和恢复。重放不增加半模拟累计进度。没有原生日志的 loss 留空并注明原因。
- `stages.csv` 的 `gpu_retention_ratio` 是实际训练卡数 / 物理幸存卡数，`active_fraction_of_initial` 的分母是初始卡数。`segments.csv` 列出每个投影阶段的资源、吞吐保持率及论文回滚秒数。
- `recovery_breakdown.csv` 分列检测、决策、通信重建、迁移或加载、重启初始化及实测重放，另列来源、墙钟和净开销。重复实验按方法、布局和适用间隔的统计见 recovery_breakdown_summary.csv。只对边界可证明互斥的阶段作堆叠，墙钟余量显示为未归因。SOFT 原生日志无法独立确定故障检测耗时，这一列为空。SOFT 通信重建合计同一计时 rank 的 world 重建、训练组重建和 active 组安装。P2P 从提交迁移计至等待完成。checkpoint 重启初始化是监督器从启动到 ready 的时长扣去 load。
- `per_repeat.csv` 和 `summary.csv` 中，ETTR = 新增提交数 × 同方法独立无故障纯计算步长 / 全窗口秒数。吞吐保持率为恢复后稳态吞吐 / 同方法、同初始布局的无故障吞吐，两者采用相同保存计费方式。无故障开销按等量工作计算，为 100 ×（方法无故障步长 / 普通 Megatron 扣除保存后的步长 − 1）。参照须匹配卡数、模型、合同、重复编号和实际的 input_sha256、effective_model、sample_anchors。没有匹配参照时比值留空。1800 秒无故障相对吞吐也先按重复配对再汇总，每项均列有效样本数。
- `timeline.csv` 和 `gpu-hours-*` 图记录累计新增有效 token。横轴为初始分配卡数 × 墙钟秒数 / 3600，另列按阶段积分的物理幸存卡时和参与训练卡时。Abort 有独立标记，之后作业预算继续计时，token 数保持不变。

## 只导入外部基线

```bash
python3 "$E/eval.py" import-measurements --manifest "$OUT/manifest.json" \
  --input /public/home/qianyj1/external_baseline/measurements.json
```

只接受 `schema_version=3`。旧结果不能通过改版本号迁移。三方核对重算策略、窗口和实际模型参数。已有本地实验请生成新 manifest 并重新采集；外部工具按以下结构导出。

| 内容 | 导入要求 |
|---|---|
| 运行身份 | `method` 为 chameleon 或 resihp。提供 `world_size, model_name, case_id, repeat_id, mode, status, contract, parallel_identity, checkpoint_interval`。合同来自对应的新 spec，布局使用外部方法实测的并行策略。 |
| 可比证据 | `ok/aborted` 必须有同一工作负载已解析的本地参考。核对 `evidence_identity` 中的 input_sha256、effective_model、sample_anchors。实际运行时信息可另外保留。 |
| 实际故障 | `recoveries` 按顺序记录实际执行的前缀。每条的 event_id、iteration、failed_ranks 与物理 trace 对应，active_ranks 只能列唯一、仍物理存活的设备。目标均已空闲时记录 no_active_target=true，活动集合不变，耗时和提交数为零。真实中止的最后一条记录 aborted=true、active_ranks=[]，不填后续事件。 |
| 阶段与成本 | `stages` 和 `recoveries` 总是数组，启动时即 OOM 可为空。`ok` 有完整故障和每个阶段，`aborted` 只提供停机前的阶段。成功阶段提供 t_s，ResiHP 还需实测 save_s 和实际保存周期（逐步保存时为 1）。可选 effective_tokens_per_sample 来自 loss mask。成功恢复提供 wall_s、rollback_s 和 recovery_credit_steps（0 或 1）。net_s 由导入器推导，提供时须与推导值一致。时间单位为秒，内存为 bytes。 |
| 进度与采样 | 可用记录须提供从第 1 步到 progress_highwater 的连续 steps。ok 的终点为 train_iters，aborted 的终点为已观察的中止故障。导入和读入统计时均按合同从普通步的 compute_s 重算 valid_steps、window_iterations 和 t_s，并核对各阶段卡数及 GBS。启动前被阻止的记录保留安检原因，训练与恢复明细为空。 |
| D 与重复 | Chameleon 对所有状态都填写非空的 `applicable_intervals_s`，仅列该策略实际测过的 D。其他 D 标为 missing_D_measurement。ResiHP 可显式声明适用间隔，省略时覆盖全部计划间隔。方法、布局、工作负载与 repeat 标识一次重复；重复导入完全相同的记录不会增加 n，争用同一 D 的冲突记录被拒绝。 |

基线运行脚本默认从相邻的 `SOFT/experiments/e2e_eval/preflight.py` 调用同一安检，也可在登录节点设置 `SOFT_REPO` 指向本检出目录。TP、PP、DP 可以不同。Chameleon 可采用 TP=1，按显存实测寻找最小合法 PP，8b 的 PP8/16、14b 的 PP16、32b 的 PP32+recompute 是候选。实际 OOM 用 status=oom 并给出 error_evidence（设备、阶段、日志），估计不可行另标 estimated_infeasible。其他无法运行的原因先记录并确认是否改条件，不更换数据、模型或 GBS。两套外部仓库的操作指令见 [Chameleon 计划](../../docs/e2e_eval/chameleon_e2e_eval_plan.md)和 [ResiHP 计划](../../docs/e2e_eval/resihp_e2e_eval_plan.md)。

## 开发机验证与真机验收

```bash
python -m pytest -q experiments/e2e_eval/tests
python -m compileall -q experiments/e2e_eval
bash -n experiments/e2e_eval/launch.sh
bash -n experiments/e2e_eval/run_node.sh
```

CPU 测试使用真正的布局和故障配置读取器、合成日志、假进程重启和两种卡数的全矩阵 dry-run。它们不能验证 HBM 是否放得下、RCCL、实际 PP/TP 通信、训练数值或 optimizer/RNG 的跨代等价性。集群 smoke 需检查 rank 日志、loss、提交样本、实际退出、加载进度、内存和容器清理，再接收正式矩阵。发生真实环境或数据不兼容时保留原始证据，先确认再变更条件。

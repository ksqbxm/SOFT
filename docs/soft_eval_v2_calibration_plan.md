# 阶段 B · 8b 精简校准

[集群入口](../scripts/batch4_cluster.py) 的 `--only calibration` 调用 [e1_grid.py](../scripts/e1_grid.py) 的 `generate --reduced`。旧的全网格生成器保留供回放。此方案包含 7 次训练、两种双机通信探针和离线计时检查。首轮 268371c 的 B 布局未进入训练循环，没有产生可用的标定库。请在新工作树、新产物目录执行完整 7 次训练。

## 首轮排查与重跑

`calibration.tar.gz` 的 SHA-256 为 `7c16d19ab23b379e9368ff0d62163cf2c7f142af9dcb39120ffeeca3609d887f`。source.json 记录 268371c 且工作树干净。按原 [e1_fit.records](../scripts/e1_fit.py) 重放，对非空文件逐卡核对迭代 3–9、布局、每步 32 个 microbatch 的前后向及窗口计数。

| 布局 | 重复 | 每次实际训练步 | 通过的 rank 文件 | 通过的卡步 | 服务记录 |
|---|---:|---:|---:|---:|---:|
| A | 2 | 10 | 16/16 | 112 | 7,168 |
| B | 2 | 0 | 0/32 | 0 | 0 |
| C | 2 | 10 | 32/32 | 224 | 14,336 |
| D | 1 | 10 | 16/16 | 112 | 7,168 |

B 的两个日志都打印了 `train_iters=10`、`skip_train=False`、`nonuniform_parallel_profile_timers=True` 和 warmup=3。输出路径正确，16 个 rank 的文件均已建立。[写入器](../Megatron-LM/megatron/core/nonuniform_parallel_profiling.py#L91)在初始化时打开文件，每个记录步结束时 flush。两次日志里均无训练迭代，从数据加载器建好到结束标记仅 10.999 和 11.037 ms。

非故障 E1 只在[首尾两段的 TP0](../pretrain_gpt_nu.py#L322)建数据。原 B 把 rank 0 放在中间的 TP8 段 [15,31)，首末段 TP0 为 8、12。[Megatron](../Megatron-LM/megatron/training/training.py#L4238)按本地 loader 设置 do_train，从全局 rank 0 广播。所有进程据此跳过 [train 调用](../hcu_megatron/training/training_nu.py#L739)，仍打印 after training is done。旧控制器只认进程退出码，产生了误导性的 done。后续五个包中共 6 次正式训练在缺库检查处终止，不产生任何生产性能结论。

[修复后的 B](../scripts/e1_grid.py)交换两个完整 8 卡节点的物理编号，按段的 rank 依次为 `[0,1] [6] [7] [2,3] [8..15] [4,5]`。两次跨机通信仍在第 4、5 段和第 5、6 段之间。层界、TP、GBS、拟合点和 D 留出均保持原值。所有精简布局生成时检查全局 rank 0 是首段或末段的 TP0。

[控制器](../scripts/batch4_cluster.py)在每次训练进程及端口清退后立即复用完整的拟合输入校验，逐卡检查文件非空，严格核对迭代 3–9 和内容，成功才写 done。失败时打印路径及原因，仅将该布局的该次重复在独立 retry 目录再跑一次。重试成功则把原记录保留在 rejected 下，将通过的一次放入 raw。若仍失败，raw 和 retry 中均保留 rejected.json，不写 done，不拟合，归档失败证据并停止后续阶段。脚本的非零退出、清退异常不自动重跑。拟合的系数、校验、阈值保持不变。数值计算依赖延至拟合时导入，登录节点做输入检查无需安装 SciPy。

在新工作树完成 HEAD 和可用空间检查后，先运行

```bash
df -h /public/home/qianyj1
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_b5_e1_retry_20261213 --only calibration --build-missing-index --checked-run
```

检查 `calibration/collection.json` 的 failures 为空、`calibration/library/calibration_*.json` 存在。不要使用旧失败目录。

## 31 个布局的用途与局限

[原网格](../scripts/e1_grid.py)在 36 GiB 限制下产生 25 个拟合布局（单机 7、双机 18）和 6 个留出布局（各 3）。每布局重复 3 次、每次 10 步，共 93 次训练。多布局用来分离层数与首末段开销，并给预测留下未参与拟合的组合。三次取中位数可降低抖动的影响，重复并不能补齐缺少的角色。

[当前拟合](../scripts/e1_fit.py)对前后向和 TP1、2、4、8 分别做非负最小二乘。每个观测是一行 `[层数, 1, 是否首段, 是否末段]`，四项系数分别是每层成本、固定成本、首段 embedding 额外成本和末段额外成本。末项包括 lm_head、末归一化和 loss 等，无法从整段时间分离出纯 lm_head 的内核时间。每个 TP 都需要四个线性无关的观测。仅测四种 TP 各一个点，必须额外假设各档共享截距或头部代价。

| TP | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 36 GiB 网格拟合矩阵秩 | 1 | 4 | 4 | 4 |
| 原留出矩阵秩（覆盖度） | 0 | 4 | 2 | 0 |
| 历史候选拟合点的秩 | 1 | 1 | 4 | 1 |
| 历史点加下表三个新布局 | 4 | 4 | 4 | 4 |

原网格的 TP1 只有 `fitting-1n-000` 的中段 4 层。CPU 将同一 TP1 点重复三次传给 fit 仍触发 `fwd TP1: three role effects and layer slope are not identifiable`。即使跑完原网格，按当前代码也无法交付四档库。留出矩阵不要求满秩，但原留出不含 TP1 和 TP8。

## 哪些历史数据可用

F、M、L 分别指首段、中段、末段，数字是层数。单位为 ms/microbatch。每个角色汇总各卡前 15 个 microbatch 的前向、后向中位数，排除末个带同步的反向，配对排除对应前向。新测 GBS 32、单副本、MBS 1 取前 31 个，另存末次与实际整步。表中 iter 是 profile 迭代号。

| 用途 | 数据 | TP 和角色 | 前向 | 后向 |
|---|---|---|---:|---:|
| 拟合先验 | T5-32 iter 4 | TP8 F20 | 62.97 | 86.13 |
| 拟合先验 | T5-32 iter 4 | TP4 M10 | 35.20 | 57.92 |
| 拟合先验 | T5-32 iter 4 | TP2 M4 | 21.97 | 38.92 |
| 拟合先验 | T5-32 iter 4 | TP1 L2 | 37.12 | 68.38 |
| 拟合先验 | 新 S15 iter 2–3 | TP4 F9 | 35.04 | 54.28 |
| 拟合先验 | 新 S15 iter 2–3 | TP4 M9 | 31.73 | 52.53 |
| 拟合先验 | 新 S15 iter 2–3 | TP4 L9 | 38.06 | 66.64 |
| 跨运行核对 | T5 健康副本 iter 4 | TP4 M9 | 31.92 | 52.51 |
| 跨运行留出 | T1-64 iter 4–6 | TP4 F9 | 35.72 | 54.46 |
| 跨运行留出 | T1-64 iter 4–6 | TP4 M9 | 31.79 | 52.35 |
| 跨运行留出 | T1-64 iter 4–6 | TP4 L9 | 38.91 | 66.28 |

T5-32 iter 5–6、S15 iter 4 仅检查同次运行的时间漂移。T1-64 的 profile 只有 rank 32–63 可归属该次运行，受损侧数据已被 T5 覆盖，不能把同一组记录一边拟合一边留出。[原始归属和旧标签修正](soft_eval_v2_profile_holdout.md)按每卡时间戳、参数量和流水线角色复核。T1-64 另有全部幸存卡的事件。事件步 5–7 实测 3.6360 s，GBS 64 对应 17.602 samples/s，可做回溯的整步 Q 对照。已看过该运行，不能声称盲测。

[历史先验提取器](../scripts/e1_priors.py)从三份 SHA-256 匹配的源包重新计算上表七个拟合点。运行 `python scripts/e1_priors.py /path/to/archives` 可复查[版本化先验](../scripts/e1_priors_v1.json)。旧日志来自有工作区改动的 `73e562e`，没有当时在线解析的库指纹。当前容器必须与历史镜像一致，且所有重复都要通过各自的启动记录、编译开关和硬件记录校验。实测 B7 的同镜像 8b 启动标识为 `b0dd2a85765bab86` 和 `88b122d2a634594b`，用于约束新建库环境。没有给旧日志补造成功标记或硬件指纹。

历史和新增服务样本仅允许缺少 reshard 结束事件，缺数必须匹配，前后向和同步记录必须齐全。每个新布局有 32 个 microbatch，每步每张卡检查 64 条阶段服务记录。跳过前三步，使用 profile 迭代 3–9。测量保持与先验相同的重叠开和 level 2 计时，按卡输出。排除最后一个 microbatch 的前后向后拟合计算时间。该时间对开启计时器敏感，不能单独证明关计时、关重叠后的性能。共用数据索引缓存，未命中时按控制器的 `--build-missing-index` 决定是否允许构建。

## 实际布局和次数

按流水线顺序书写 TP×层数。单副本、共 36 层。物理分配先按 TP 递减、同宽按段号排连续 rank，B 再按上文置换两个节点，保证 TP 不跨 8 卡节点。A 原提案首段 1×3，按[重新拟合的 B7 模型](soft_eval_v2_batch5_memory.md)估算峰值 37.11 GiB，超过 36 GiB，已将首段一层移至末段。这里按没有旧状态的固定微基准对 36 GiB 做直接筛选。30.6 GiB 的带余量限额仅用于故障恢复候选。

| 编号 | 卡 | 8b 布局 | 用于拟合的新点 | 峰值估计 GiB | 次数 |
|---|---:|---|---|---:|---:|
| A | 8 | 1×2 / 1×4 / 2×9 / 4×21 | TP1 F2、M4，TP2 M9 | 30.14 | 2 |
| B | 16 | 2×5 / 1×2 / 1×3 / 2×5 / 8×16 / 2×5 | TP2 F5、L5，TP1 M2，TP8 M16 | 34.97 | 2 |
| C | 16 | 8×12 / 8×24 | TP8 F12、L24 | 19.18 | 2 |
| D | 16 | 1×2 / 1×3 / 2×6 / 4×9 / 8×16 | 整体留出，仅评分 | 31.53 | 1 |

TP1、2、8 各缺三个独立点，至少需 33 个卡位。单次最多 16 卡，三种布局是下限。A 的 TP4 L21、B 的 TP1 M3 和 TP2 M5 只用于交叉检查。各次服务中位值和用途保存在 `calibration/e1_fit.json` 的 `repeat_services`。TP4 斜率依赖 9 与 10 层的差，TP8 的首段斜率混用了历史和新运行，应检查重复差异和跨运行偏差。

每次 10 步，按 2–4 分钟预算，另有[双机 P2P](../multi/check_nodes/probe_p2p_bw.py)与[建组探针](../multi/check_nodes/probe_pg_cost.py)各 1 次。区分节点内外延迟、带宽和 16 MiB 激活到达 leader 后对 TP2/4/8 广播的代价。TP1 无组内广播。PG 服务于建组项。加预检、校验、拟合和打包预计 30–55 分钟，取决于容器启动、索引缓存命中和探针耗时。

## 留出检验及产物

- `calibration/grid/` 与 `layouts.txt` 记录布局，`raw/布局/r序号/` 记录启动环境、逐卡 profile、日志和完成标记。所有服务点和预热步都可核对。两个通信探针在 `probes/` 下。
- `timer_diff.json` 分开记录 A–D 的 profile 墙钟与 1F1B 估计差。建库仅取 A/B/C 六次运行的残差中位数，负值截到零。D 完全独立，留作逐段和整步检验。库 `library/calibration_模型_硬件.json` 的 `reduced_holdout` 给出 D 的实测 profile 墙钟、冷启动和校准预测、Q 相对误差。profile 不含优化器与提交，不能替代正式吞吐。
- D 是单副本，覆盖不到跨副本梯度同步。固定布局测量是独立留出，建库显式拒收带 `pin_resihp` 的 spec 或 measurements。正式应用仍需按真实布局、每副本 microbatch 和全局提交样本做独立 32/64 卡对照。Q 误差按 ±10% 验收，R 另与同口径实测 net 核对，进入 ±25% 前不作 fault-aware 结论。

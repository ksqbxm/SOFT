# SOFT 256 卡链式实验 · 第一阶段集群手册

只采集标定、CPU 决策路径和 32B 无故障显存。此阶段没有 14B GPU 主链、32B 故障训练、拼接、作图或消融。登录节点优先使用 `zz-login02`。从已核对完整提交号的独立干净工作树启动，不复用旧目录。两段可使用不同的现有 Slurm 分配。

## 第一段 · 2 个节点

控制器启动时打印自己的 PID 和产物根目录。若未继承分配号，输入已有的数字作业号。先通过 `check_idle.py` 实测节点，按本次 TRUE_IDLE 结果选择，不排除历史名单上的空闲节点。随后先渲染预演再逐项运行。缺少 helpers_cpp 时在共享工作树编译并导入。只有明确传入 `--build-missing-index` 才允许在记录缓存路径和键后补建共享索引。

```bash
(
set -eu
df -h /public/home/qianyj1
cd /public/home/qianyj1/harry/lxh/SOFT-chain-256-p1-20261214
python3 -B -c 'import shutil,sys,subprocess as sp
if shutil.disk_usage("/public/home/qianyj1/harry/lxh/e2e_runs").free < 200000000000 or sp.check_output(["git","status","--porcelain"]):
    sys.exit("Insufficient disk space or dirty checkout")'
python3 -B experiments/e2e_eval/faults/gen_sequences.py --check experiments/e2e_eval/faults
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1 --only node0-check,cal14,t3-14b,p3-cpu --build-missing-index --checked-run
cd /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1
sha256sum -c node0-check.tar.gz.sha256 cal14.tar.gz.sha256 t3-14b.tar.gz.sha256 p3-cpu.tar.gz.sha256
)
```

| 阶段 | 预计耗时 | 核验及回传 |
|---|---|---|
| node0-check | 1–3 分钟 | 双节点仅 CPU。第 7 号 worker 正常退出，确认同节点的进程消失，再由 15 个幸存者通过同一个 TCPStore 完成挑战应答。通过进程清退确认后发布 `node0-check/verified.json`。 |
| cal14 | 45–75 分钟 | 16 卡，9 次各 10 步。回传 `cal14/library/`、`e1_fit.json`、`timer_diff.json`、逐卡 profile 和通信探针。 |
| t3-14b | 5–20 分钟 | 仅 CPU。回传 `t3-14b/report/`，包括 summary.json、events.csv、comparisons.json、paths/。 |
| p3-cpu | 1–3 分钟 | 仅 CPU。回传 `p3-cpu/report/`，两条 32B 先验路径共 64 行。[本地逐故障结果](chain_p3_32b_cpu.md)可直接复核。 |

每项在第一段产物根目录直接生成同名 tar.gz 和 tar.gz.sha256。CPU 任务在同镜像内运行，禁用 GPU 可见性，Slurm step 指定 `--gres=none`。子进程通过 DEVNULL 运行 srun，等价于 `< /dev/null`。先测节点 0 是为了让标定成功后立即执行带凭据的 T3。

### 14B 采集和检查

单副本、每次 GBS16、MBS1、seq2048、BF16、全重算，梯度重叠关闭。仅采集开启 level 2 和逐卡 profile。下表为 TP 宽度 × 层数。每个 TP 组留在一个节点内，首段 TP leader 为 rank 0。

| 编号 | 布局 | 次数 |
|---|---|---:|
| A | 1×1 / 2×4 / 8×24 / 4×10 / 1×1 | 2 |
| B | 2×4 / 1×2 / 1×4 / 2×10 / 8×16 / 2×4 | 2 |
| C | 8×17 / 4×13 / 4×10 | 2 |
| D | 4×9 / 4×9 / 8×22 | 2 |
| E | 1×2 / 1×3 / 2×6 / 4×11 / 8×18 | 1 |

每次 16 卡 × 7 步 × 16 微批 × 2 个方向，严格校验迭代 3–9 的 3584 条服务记录，合计 32256 条。完成前拒绝空文件、漏步、漏卡和无效微批。仅采集校验失败时隔离该次重复并重试一次。OOM、进程异常、清退失败均应停下检查。只用 A–D 拟合，最后一个微批不参与服务拟合。E 的分段与整步误差单独保留。探针测量 20 MiB 激活、TP2/4/8 广播与建组。单副本无法标定 DP 同步及跨布局同步，两项在库中均明确标为 prior。未覆盖的 WORLD 规模、恢复步及显存模型也依赖先验。

### 14B 路径放行规则

读取[冻结序列](../experiments/e2e_eval/faults/README.md)。A-11、A-22、A-33 各有 32 次单卡故障，B-11 有 16 次单卡和 2 次整节点，均累计丢 32 张卡。每个序列从 TP8×PP4×DP8、GBS128 独立开始。按 300、600、1200、1800、3600 秒分别计算 30.6 和 36 GiB 两种预算，共 40 条路径、1140 个事件位置。

`summary.json` 的 `gate_ok` 只有在 30.6 GiB 全部路径均可行、每次余量至少 1 GiB 且运行时控制节点检查通过后才为真。36 GiB 仅作 CPU 对照。每个故障按上一轮实际布局重新搜索，闲置卡不可回填。命中闲置卡时计入物理丢卡，保留布局和独立事件。失败后该路径余下事件标为 not_run。校验所选峰值和每段峰值、GBS、Q、J 及存活卡集合。CPU 使用生产候选模板和评估数上限，关闭墙钟搜索截止时间，线上保留原有时限。比较时须核实线上布局及预测步长。

`comparisons.json` 含同一预算下相对 600 秒的路径差异，以及同一 MTTI 下从 30.6 到 36 GiB 的吞吐差额和百分比。先看 first_fork 和 same_source_layout，再看 other_exceeds_reference_budget。后续分歧可能沿自此前布局。GPU 主链不得因为对照预算更优就改变正式预算。节点 0 的非零 worker 需要将已通过的 verified.json 路径作为 SOFT_CHAIN_NODE0_RECEIPT 传入后续链式环境，rank 0 和整节点 0 仍受保护。探针不验证 GPU 集合通信。

如 T3 单独重跑，使用第一段原始目录里的标定库和凭据。原始目录只读，重跑使用新目录。

```bash
(
set -eu
df -h /public/home/qianyj1
cd /public/home/qianyj1/harry/lxh/SOFT-chain-256-p1-20261214
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_t3_retry1 --only t3-14b --calibration-root /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1/cal14/library --node0-verified /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1/node0-check/verified.json --checked-run
)
```

## 第二段 · 32 个节点

使用同一工作树。两个 32B 无故障试验按 PP4、PP8 顺序，各 20 步，各预留 10–20 分钟。两组 GBS128、MBS1、seq2048、TP8、全重算。依次为 DP8 每副本 16 个微批、DP4 每副本 32 个微批。禁用编译、梯度重叠、诊断计时和 profile。无需 32B 标定库。

```bash
(
set -eu
df -h /public/home/qianyj1
cd /public/home/qianyj1/harry/lxh/SOFT-chain-256-p1-20261214
python3 -B -c 'import json,shutil,subprocess as sp,sys
from pathlib import Path
base=Path("/public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1")
if shutil.disk_usage(base).free < 200000000000 or sp.check_output(["git","status","--porcelain"]) or sp.check_output(["git","rev-parse","HEAD"],text=True).strip()!=json.loads((base/"source.json").read_text())["source"]["commit"]:
    sys.exit("Insufficient disk space, dirty checkout or wrong HEAD")'
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p3 --only p3-pp4,p3-pp8 --build-missing-index --checked-run
cd /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p3
sha256sum -c p3-pp4.tar.gz.sha256 p3-pp8.tar.gz.sha256
)
```

回传 `p3-pp4.tar.gz`、`p3-pp8.tar.gz` 和各自的 SHA-256。每包重点查看 `soft-32b-no_fault-r0/measurements/p3_memory.json`，必须具备 256 卡、每卡 20 步、每次 2560 个全局样本。启动峰值与训练峰值分列，预分配 36 GiB 会影响 reserved。预算余量按训练 max_allocated 计算，保留负值。capacity 减 allocated 或 reserved 只是容量差额，不能代替硬件实时 free。无故障试验不按 30.6 GiB 提前拒绝，从而能如实报告是否超出这条候选线。

## 失败与中止

每个输出目录及预演目录首次运行时必须不存在。空间不足 200 GB 时停止。中止时优先在启动控制器的终端按 Ctrl+C。也可在另一终端用 `ps -p PID -o pid,ppid,etime,args` 核实本次命令和独有目录后，向该控制器 PID 发送 `kill -TERM PID`。控制器回收自己的子进程，不取消共享作业。不要按用户名或进程名批量清理。

失败时回传失败阶段的压缩包和校验文件，附对应 rank 的异常片段。只保留有限行数的 failure_excerpt.json，服务器原始日志、检查点和 measurements 目录不删除。发生 OOM 或清退异常后停止。复跑时把输入和输出分开，只针对失败项指定全新目录。若控制器在归档前退出，保留 collection.json、preflight、控制器终端末尾以及相关 rank 日志片段。

[四仓排查说明](handoff_rank0_dataloader.md)包括 rank 0 供数资格、训练标志广播、共享文件系统可见性和验收办法。容器创建的临时标定库默认可能只有创建者可读，发布前为非敏感的标定 JSON 设置 0644，避免宿主账号无法归档。使用不同容器 UID 的基线也应核实文件权限。

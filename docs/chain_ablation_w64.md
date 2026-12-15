# SOFT 64 卡消融运行单

只跑 8 节点，每节点 8 卡。使用 Qwen3-14B、40 层、TP4、PP8、DP2、GBS256、MBS1、MTTI 2400 秒。每档执行一次 CPU T3 制表和一条 `A-11-w64` 链，含 8 次单卡故障。L3 引用 5358fc6 的主实验 A 链。不要单独运行不带 `--ablation` 的第 2 项，该命令会启动完整主实验。

## 1. 启动前

在 zz-login02 进入此次消融提交的干净工作树，沿用主实验的容器和共享目录。使用已有分配，控制器会检查设备空闲。每项开始前确认 `/public/home/qianyj1` 剩余至少 30 GB。保持原始目录不变。

```bash
set -eu
export LAUNCH_BACKEND=torchrun
ROOT=/public/home/qianyj1/harry/lxh/e2e_runs
HEAD_FULL=$(git rev-parse HEAD)
H=$(git rev-parse --short=7 HEAD | cut -c1-7)
git merge-base --is-ancestor 5358fc663b423f0dee5a85ab2128abdc1b8bc2c0 "$HEAD_FULL"
test -z "$(git status --porcelain)"
df -h /public/home/qianyj1
test -f "$ROOT/soft_chain_20261214_p1/node0-check/verified.json"
test -d "$ROOT/soft_chain_sync14_8cbd981/sync14/library"
test -f "$ROOT/soft_chain_smoke_5358fc6/smoke/run/chain_summary.json"
test -f "$ROOT/soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
read -rp '已有 8 节点分配的作业号 ' JOB
```

复用 5358fc6 的 smoke、64 卡 t0 实测 DP2 和原共享样本。控制器检查旧提交、DP 样本、校验和及缓存，决策表须绑定当前消融提交与档位。不会另起 t0、参考链、B 链或其他规模。每条链内保留原有的 20 步初始测量，用于故障定时和恢复计费。

## 2. 按顺序逐条执行

每行完成且验签通过后再开始下一行，顺序为 L0、L1、L2。控制器在每条链启动前预演，标准输入与 srun 隔离。沿用 `NU_DISABLE_SPLIT_GROUP=1`，只执行离线表，在线复算仅观察。

```bash
python3 -B scripts/chain_suite.py 2 --commit "$HEAD_FULL" --jobid "$JOB" --ablation drop_group_heuristic
python3 -B scripts/chain_suite.py 2 --commit "$HEAD_FULL" --jobid "$JOB" --ablation drop_group_planner
python3 -B scripts/chain_suite.py 2 --commit "$HEAD_FULL" --jobid "$JOB" --ablation flex_heuristic
```

以下为已有 64 卡 t0 标定下的本地 T3 预演，显存是预测峰值。GPU 放行要求稳态不超过 29.6 GiB，恢复瞬态不超过 67,628,957,696 字节且满足实际设备余量。三档布局均与[CPU 对照](chain_ablation_cpu.md)逐事件一致。

| 级别 | 预演通过 | 稳态 GiB | 瞬态 GiB | 最终活动卡 | rank 0 |
|---|---:|---:|---:|---:|---|
| L0 | 8/8 | 23.83 | 57.40 | 32 | 第 4 次后仅保留控制面 |
| L1 | 8/8 | 18.25 | 47.55 | 32 | 第 4 次后仅保留控制面 |
| L2 | 8/8 | 16.10 | 41.26 | 56 | 持续训练 |

## 3. 验收与回传

每档独立保存 T3 包、主链包及对应的 `.sha256`。主链包内含 `run/chain_summary.json`、决策表、在线复算、逐卡测量和运行证据。失败时保留错误片段，停止当前链。中断只在前台控制器按 Ctrl+C，不取消共享作业。

```bash
for mode in drop_group_heuristic drop_group_planner flex_heuristic; do
    prefix="soft_chain_w64_${H}_${mode}"
    main="$ROOT/${prefix}_main"
    (cd "$ROOT" && sha256sum -c "${prefix}_t3.tar.gz.sha256")
    (cd "$main" && sha256sum -c A-11-w64.tar.gz.sha256)
    python3 -B experiments/e2e_eval/chain_report.py "$main/A-11-w64/run"
done
```

交接时保留包含档位的父目录，避免三份同名主链包互相覆盖。L3 读取 `$ROOT/soft_chain_w64_5358fc6_main/A-11-w64`，128 卡对照引用原有 `soft_chain_w128_5358fc6_main/A-11-w128`。测量字段、验算和打包规则见[主链测量约定](e2e_chain_schema.md)。

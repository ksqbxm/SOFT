# Mistral 同时掉卡实验运行单

四个仓库各有本地分支 `codex/mistral-burst-v4`。部署包的 `versions.json` 固定四个提交。SOFT、ResiHP、Chameleon 在集群上各建一个独立浅工作树。NCCLX 对照使用第四仓的 `nx/hygon_adapter` 和集群已有的海光 RCCLX 库。使用原生 `ncclCommShrink` 收缩 DP 组，整副本退役策略由训练适配层执行。论文建议标注 **RCCLX shrink + FTAR-style replica retirement**。本次未改 RCCLX 内核，也未复现完整 NCCLX 论文。

## 1　冻结的 48 个独立短测

| 模型及模型目录 | DCU / 节点 | GBS | 同时损失 DCU 数 | SOFT | ResiHP | Chameleon | RCCLX |
|---|---|---|---|---|---|---|---|
| [Mistral-7B-v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3/tree/main) | 64 / 8 | 256 | 1、2、4、8 | 2/8 | 2/8 | 1/8 | 2/8 |
| [Mistral-Nemo-Base-2407](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407/tree/main) | 128 / 16 | 512 | 1、4、8、16 | 2/8 | 2/8 或 4/8 | 1/8 | 2/8 |
| [Mistral-Small-24B-Base-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Base-2501/tree/main) | 256 / 32 | 1024 | 1、8、16、32 | 4/8 | 4/8 | 1/16 | 4/8 |

表中布局为 TP/PP，DP 由卡数除以 TP×PP。12B 的 ResiHP 在 S8 和 S16 采用 4/8。依据 `mistral_screen.md` 中各系统的历史代价初筛冻结初始布局，各自在故障后按原生规则恢复。保留各基线较慢布局的敏感性数据，主比较只用上述候选。缺测或失败不得改用较慢基线来算倍率。旧 Qwen 测量仅用于估时及筛选，不进入正式结果。

四端使用 `burst_v4.json`，文件 SHA-256 为 `40296e4206ee42e3209c67ccff5756e9e9a2b5afc1e6d43e5b55dcbac0a71439`。随机初始化，BF16，序列 2048，微批大小 1，种子 1234，关闭 SP、编译和梯度重叠，整层重算，无检查点。学习率从 1e-5 余弦衰减至 1e-6，无预热，三个规模衰减长度分别为 92/164/308 步。64/128 卡不设 `NCCL_MAX_NCHANNELS`，256 卡设为 16。TP 头维固定 128，按模型设置 RoPE 和词表，关闭 QK LayerNorm。

每次独立启动，前 6 步健康，第 7 步在第 4–6 步耗时中位数的 0.20239074186485384 倍处触发一次同步失效，在通信安全点退出。作废部分不计样本，从提交 6 重放第 7 批。第 8、9 步为余波，第 10–12 步估算稳态，若总体 CV 大于 3% 则逐步加长至最多 15 步。这里没有连续失效或集合通信中途强杀。

## 2　部署和前置条件

只在 zz-login02 执行。包和同名 `.sha256` 已传到 `/public/home/qianyj1/harry/lxh/e2e_runs/` 后，用随交付给出的准确文件名校验并解压到新建的 `mistral_v4a`，再在解压目录运行以下命令。安装器拒绝已有工作树，不向原仓库写入。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/mistral_v4a
df -h /public/home/qianyj1
python3 -c 'import shutil,sys; sys.exit(shutil.disk_usage(".").free < 30000000000)' &&
sha256sum -c SHA256SUMS &&
python3 -B install.py &&
cat versions.json
```

登录节点需要可用的 Python 3.10+、Git、tmux 和 Slurm；训练镜像需要 NumPy、tokenizers 和集群的 DTK 环境。请确认以下资源可用。

- 共享根目录为 `/public/home/qianyj1/harry/lxh/e2e_runs`。已有 `check_idle.py`、`soft_chain_20261214_p1/node0-check/verified.json`、`soft_samples_14b_s1234_n192000_v1` 和原始 Qwen3-8B tokenizer。需要保留旧缓存不变。
- 将上表三个模型目录的官方 `tokenizer.json` 分别放到共享根目录的 `mistral_tokenizers/模型目录名/tokenizer.json`。无需下载模型权重。缓存生成会解码共享 Qwen 样本的前 2560 行，再按各模型分词，循环成 192000 行，四端读取同一份只读文件。每模型约 11.0 GB，共约 33 GB，另留产物空间及 30 GB 空闲余量。
- RCCLX 需要共享根目录内原先的 `rcclx_lib_de5d524cbd/prefix/lib/librccl.so` 及其 SONAME 链接、`rcclx_deps_90d3d747b6/deps_v1`，指纹及镜像要求见 [适配说明](../nx/hygon_adapter/README.md)。运行包不含二进制库、镜像、数据或凭据。

## 3　登录节点运行

用新会话。在每个并行分配中只输入本轮获准、剩余时间充足的 RUNNING 作业号，按优先级用逗号分隔。每个阶段运行前检查磁盘，排除黑名单及活跃用户步，使用原生 check_idle 检查 TRUE_IDLE。子进程在单独的 tmux 会话运行。若节点不足，保留现场、重新检查可用分配。不要取消共享作业或删除输出。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/mistral_v4a
tmux new-session -s m4_console
```

下列第一组三条只打印命令。执行命令必须在含 `soft`、`rh`、`ch`、`nx` 的上述目录运行。

```bash
python3 -B soft/scripts/mistral_matrix.py --model m7b
python3 -B soft/scripts/mistral_matrix.py --model m12b
python3 -B soft/scripts/mistral_matrix.py --model m24b
```

先运行 7B 的准备流程。每档只生成一次样本，一次本模型 E1 标定及留出检查，一次跨布局同步标定，一次两节点缩层 SOFT 冒烟，一次 20 步 t0 和一组四档 T3。冒烟与 t0 不计入 48 个测量点。SOFT 稳态预算 30.6 GiB，另需至少 1 GiB 稳态余量，恢复期扣除 10 GiB 外部占用与 1 GiB 安全余量。T3 不通过必须先检查证据。

```bash
python3 -B soft/scripts/mistral_matrix.py --model m7b --only prep --execute
```

建议先看 7B S1 四端是否都能完成，再利用同一批 8 节点跑其他档位。两条命令合计 16 例，已分组运行时不要再跑 7B 的 formal 全集。

```bash
python3 -B soft/scripts/mistral_matrix.py --model m7b --only soft_S1,rh_S1,ch_S1,nx_S1 --execute
python3 -B soft/scripts/mistral_matrix.py --model m7b --only soft_S2,rh_S2,ch_S2,nx_S2,soft_S4,rh_S4,ch_S4,nx_S4,soft_S8,rh_S8,ch_S8,nx_S8 --execute
```

12B、24B 依次执行。每组准备和正式分开，便于切换分配。

```bash
python3 -B soft/scripts/mistral_matrix.py --model m12b --only prep --execute
python3 -B soft/scripts/mistral_matrix.py --model m12b --only formal --execute
python3 -B soft/scripts/mistral_matrix.py --model m24b --only prep --execute
python3 -B soft/scripts/mistral_matrix.py --model m24b --only formal --execute
```

各自的 `--only` 可选 `samples,cal,sync,smoke,t0,t3` 的子集或单独用例。缓存若已在指定路径导出且核验通过，可跳过 samples。正式用例失败后保留各次日志，使用相同 tag 加 `--retry 2` 换目录重跑同一项，例如 `python3 -B soft/scripts/mistral_matrix.py --model m7b --only nx_S1 --retry 2 --execute`。不改物理位置或策略。输出目录已有成功报告时拒绝覆盖。准备阶段失败时用新 tag 和已验证缓存重新开始其余准备步骤。中途停止只向本次运行的子会话发送 Ctrl-C，例如 `tmux send-keys -t m4_v4a_m7b_soft_S1 C-c`，然后核对本轮 step 是否已退出。

| 时间预算 | 7B | 12B | 24B |
|---|---:|---:|---:|
| 计算与同步标定（节点数） | 45 + 25 分钟（2、4） | 75 + 55 分钟（2、4） | 65 + 35 分钟（3、6） |
| 各 16 个正式训练窗口，按 12 步估计 | 93 分钟 | 122 分钟 | 255 分钟 |

按历史相邻档实测和外推，合计约 7 小时 50 分钟训练窗口。计入约 5 小时标定、49 分钟 t0、30–51 分钟冒烟、98 分钟 Chameleon 预计算及每例 2–4 分钟启动收尾，串行约 17–20 小时。缓存生成、CPU 搜索、排队、追加步、失败重跑另计。24B 的估时误差最大。

## 4　结果与核验

报告根目录 `m4_v4a_reports/模型代号/` 中每例有日志、退出码及成功后的 `系统_档位/chain_summary.json` 和 `source.txt`。其他目录以 `m4_v4a_模型代号_阶段` 命名，Chameleon 使用原生随机目录，路径见日志的 SUITE 行。查看 SOFT 的 `m4_v4a_模型代号_t3/tables/summary.json` 及四份表。报告可增量生成，每次选择新输出目录。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/mistral_v4a
df -h /public/home/qianyj1
python3 -c 'import shutil,sys; sys.exit(shutil.disk_usage(".").free < 30000000000)' &&
python3 -B soft/scripts/mistral_results.py ../m4_v4a_reports --output ../m4_v4a_figures --no-plot
```

回传 `m4_v4a_reports`、三档 T3 表和标定报告。出错时补对应原始日志片段。绘图在有 Matplotlib 3.7+ 的机器省略 `--no-plot`，用新输出目录。

- `measured.csv` 为实测提交样本数除以第一次计时开始至末次提交的耗时，另列所有系统共同的前 12 步。故障步包含废弃计算、恢复及重放，不能再减一次恢复代价。保留 CV 标记。
- `replay.csv` 每个规模使用最大同时掉卡档，观察窗 T 分别为 2 小时、1 小时、45 分钟和 30 分钟，中点注入一次。设 h 为信号前作废时间，w 为从信号到第 7 步提交加第 8、9 步耗时，总样本估计为 `(T/2 − h) Q0 + 3 GBS + (T/2 − w) Qpost`，再除以 T。半窗不足时标记 insufficient_window。结果仅表示单次故障窗口回放，不推断连续多次故障的长期吞吐。
- `speedups.csv` 同时报 SOFT 对各基线和对最快完整基线的比值，缺一条基线不报最快倍率。失败、缺测及污染项的吞吐留空。图 `mistral.png` 的上排为实测，下排为回放。

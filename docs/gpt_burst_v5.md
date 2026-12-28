# Dense GPT v5 同时失效对照实验

## 冻结配置

四个仓库各有独立分支 `codex/dense-gpt-burst-v5`。离线部署包的 `versions.json` 固定各仓版本，SOFT、ResiHP、Chameleon 使用完整提交快照，NCCLX 使用 Hygon 训练适配层和集群已有 RCCLX 库。底层通信器采用原生 shrink，训练侧整副本退役，在论文中标作 **RCCLX shrink + FTAR-style replica retirement**。

| 模型标识 | 实际参数量 | 层数 / 隐藏维 / 头数 | 卡数与 GBS | 同时掉卡 | SOFT / ResiHP / NCCLX 起点 TP×PP×DP | Chameleon 起点 |
|---|---:|---|---|---|---|---|
| g6b7 | 6,870,802,432 | 32 / 4096 / 32 | 64 / 256 | 1、2、4、8 | 8×4×2 | 1×8×8 |
| g13b | 13,118,515,200 | 40 / 5120 / 40 | 128 / 512 | 1、4、8、16 | 8×8×2 | 1×16×8 |
| g30b | 30,345,082,880 | 48 / 7168 / 56 | 256 / 1024 | 1、8、16、32 | 8×16×2 | 1×32×8 |

采用自定义 Dense GPT 配置，随机初始化。MHA，头维 128，FFN 4H，GELU，带仿射参数的 LayerNorm，学习式绝对位置嵌入，不共享输入输出权重，线性层无偏置。词表填充至 51200，使用包内的 [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json)。序列 2048，MBS 1，种子 1234，BF16，SP 关闭，梯度重叠和编译关闭，全层重算，dropout 0.1。不写检查点。学习率由 1e-5 余弦衰减至 1e-6，无预热，三个规模分别衰减 92、164、308 步。64/128 卡不设 NCCL_MAX_NCHANNELS，256 卡设为 16。

四仓 `burst_v5.json` 的 SHA-256 为 `452b107c9bf618cc8b0589e9a55e56e9694cfde0ade622119433df0f85585bd7`。64、128、256 卡的 S1 分别击中 rank 9、17、33。多卡档从列表 8–15、40–47、72–79、104–111 开始取对应数量的物理 rank。每个用例独立启动。训练 6 步，在第 7 步按步骤 4–6 耗时中位数的 0.20239074186485384 倍发出同步故障信号，通信安全点退出。中断部分不计入有效样本，重放第 7 批，8、9 步记余波，10–12 步测稳态，CV 超过 3% 逐步延至最多 15 步。故障后各系统按原生策略恢复，不强制使用 CPU 预测布局。

## 运行前

在 zz-login02 按外部 START 运行单安装到新目录。使用 tmux，每次输入本轮获准的 RUNNING 作业号，多作业逗号分隔。运行器仅对点名作业选节点，检查 Slurm 在用节点、黑名单与 check_idle.py。只在现有分配内启动 step。不得提交新作业、取消整作业、复用输出目录或清理其他用户文件。每个阶段先执行 `df -h /public/home/qianyj1` 并检查至少 30 GB 可用。输入端保留原 14B 共享缓存、原 Qwen3-8B tokenizer、node0 校验回执与已验证的 RCCLX 私有库。只有样本生成需要解码旧语料。新缓存分模型独立发布，所有系统读取同一模型的一份缓存。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
sha256sum -c SHA256SUMS &&
ls -l gpt_tokenizers/gpt2/tokenizer.json ../check_idle.py ../soft_samples_14b_s1234_n192000_v1/cache.json ../soft_chain_20261214_p1/node0-check/verified.json ../rcclx_lib_de5d524cbd/prefix/lib/librccl.so ../rcclx_deps_90d3d747b6/deps_v1/lib/libzstd.so /public/home/qianyj1/yuhui/models/Qwen3-8B/tokenizer.json &&
python3 -B soft/scripts/gpt_matrix.py --layout-policy common --model g6b7 &&
python3 -B soft/scripts/gpt_matrix.py --layout-policy common --model g13b &&
python3 -B soft/scripts/gpt_matrix.py --layout-policy common --model g30b
```

## 共同起点与正式运行

默认标签为 `v5b`，策略为 `common`。三家每个节点一个 TP8 段，每档两个初始副本。每段层数分别为 8、5、3，每副本微批分别为 128、256、512。Chameleon 保留 TP1、DP8，独立分区。三个共同起点按四档 SOFT 相对当档最快基线的预测吞吐倍率几何平均筛选，论文请注明这一条件。两种旧布局选项仅供复现旧实验。

每个模型需要六项准备工作和 16 个正式用例。先跑 64 卡，再跑 128 和 256 卡。按规模分别粘贴下面一段，每次程序询问时输入当次获准的作业号。每段先做准备，再单独跑四个系统的 S1，成功后继续剩余 12 项。遇错即停，不跳过失败，不复用输出目录。

| 阶段 | 对应命令选项 | 64 / 128 / 256 卡所需节点 | 用途 |
|---|---|---|---|
| 样本 | samples | 1 / 1 / 1 | CPU 导出对应模型的只读缓存 |
| 标定 | cal | 2 / 2 / 3 | 采集该模型的计算与通信代价 |
| 同步 | sync | 4 / 4 / 6 | 跨布局同步标定 |
| 冒烟 | smoke | 2 / 2 / 2 | 缩层、两次故障，校验会合与恢复 |
| t0 | t0 | 8 / 16 / 32 | 用共同起点测 20 步，取得本模型 DP2 证据 |
| 离线规划 | t3 | 1 / 1 / 1 | CPU 生成四档 SOFT 表，必须全部过闸 |
| 正式用例 | formal | 8 / 16 / 32 | 各系统依原生策略恢复，分别保存结果 |

`--only prep` 依次执行前六项。如已有本模型校验通过的 v5 样本缓存，**只将对应模型的 `--only prep` 替换为 `--only cal,sync,smoke,t0,t3`**。可在上级目录检查 `soft_samples_g6b7_s1234_n192000_v5`、`soft_samples_g13b_s1234_n192000_v5`、`soft_samples_g30b_s1234_n192000_v5`。若已有目录但证据不完整，应停下排查。未收到足量节点时可先做 `--only samples,cal,sync,smoke`，正式分配后再做 `--only t0,t3`。不得混用 Qwen 表、旧起点 t0 或 CPU 预测文件。

### 64 卡 · 6.7B · 8 节点

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --layout-policy common --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --layout-policy common --only soft_S1,rh_S1,ch_S1,nx_S1 --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --layout-policy common --only soft_S2,rh_S2,ch_S2,nx_S2,soft_S4,rh_S4,ch_S4,nx_S4,soft_S8,rh_S8,ch_S8,nx_S8 --execute
```

### 128 卡 · 13B · 16 节点

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
python3 -B soft/scripts/gpt_matrix.py --model g13b --layout-policy common --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g13b --layout-policy common --only soft_S1,rh_S1,ch_S1,nx_S1 --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g13b --layout-policy common --only soft_S4,rh_S4,ch_S4,nx_S4,soft_S8,rh_S8,ch_S8,nx_S8,soft_S16,rh_S16,ch_S16,nx_S16 --execute
```

### 256 卡 · 30B · 32 节点

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
python3 -B soft/scripts/gpt_matrix.py --model g30b --layout-policy common --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g30b --layout-policy common --only soft_S1,rh_S1,ch_S1,nx_S1 --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g30b --layout-policy common --only soft_S8,rh_S8,ch_S8,nx_S8,soft_S16,rh_S16,ch_S16,nx_S16,soft_S32,rh_S32,ch_S32,nx_S32 --execute
```

### 时间与续跑

按 CPU 估算，四系统每规模 16 项的前 12 步合计约 77、104、220 分钟，总计约 6 小时 41 分。另留标定、启动、排队、额外稳态步和重试时间。30B 的部分估算来自 128 卡 Qwen 32B 结果，不能据此设硬超时。

每项在独立 tmux 子会话运行，控制器会打印会话名和日志路径。中断后先检查会话和对应报告，防止原 step 尚未结束时重启。若要停止，先停止自己的外层控制器，再仅停止自己刚启动的子进程，不取消作业。不要删除旧目录。

成功用例已有报告时不重复运行。失败的正式用例可用独立后缀重跑。例如重跑 128 卡 ResiHP S8 时执行以下命令，随后对尚未开始的用例用 `--only` 逐项指定，仅重试项加 `--retry`。准备阶段失败要先排查，换全新 `--tag` 时各阶段使用同一标签。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
python3 -B soft/scripts/gpt_matrix.py --model g13b --layout-policy common --only rh_S8 --retry 1 --execute
```

## 数据回传

逐项报告和日志在上级目录 `g5_v5b_common_reports`，按模型和用例分开。另保留各模型相应的 `g5_v5b_common_模型_t3/tables`、t0 回执、标定库和 sync 证据。原始产物目录可在对应的 source.txt 查看。优先保留失败用例的首错日志、对应 rank 和用例现场。生成结果时将校验三家实际起点的逐卡、层区间及微批映射，Chameleon 校验 TP1、DP8 和对应 PP。恢复后的布局不参与起点约束。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5b &&
df -h /public/home/qianyj1 &&
python3 -c 'import shutil,sys; sys.exit(shutil.disk_usage(".").free < 30000000000)' &&
python3 -B soft/scripts/gpt_results.py ../g5_v5b_common_reports --output ../g5_v5b_common_figures --no-plot
```

保留 `measured.csv`、`replay.csv`、`speedups.csv` 与 `layout_policy.txt`。绘图环境安装 Matplotlib 3.7+ 后去掉 --no-plot，另选新输出目录。主表建议以 first12 固定步数比较，full 保留扩展步结果。缺测、失败和污染均留空。下排用每个规模最大掉卡档在窗口 T 中点注入一次，T 为 2 h、1 h、45 min、30 min。若 h 为信号前作废耗时，w 为信号至恢复提交加两步余波，吞吐为 `((T/2 − h) Q0 + 3 GBS + (T/2 − w) Qpost) / T`。半窗不足时留空。该回放只描述单次故障窗口，不代表多次故障的长期频率效应。

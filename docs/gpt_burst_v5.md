# Dense GPT v5 同时失效对照实验

## 冻结配置

四个仓库各有独立分支 `codex/dense-gpt-burst-v5`。离线部署包的 `versions.json` 固定各仓版本，SOFT、ResiHP、Chameleon 使用完整提交快照，NCCLX 使用 Hygon 训练适配层和集群已有 RCCLX 库。底层通信器采用原生 shrink，训练侧整副本退役，在论文中标作 **RCCLX shrink + FTAR-style replica retirement**。

| 模型标识 | 实际参数量 | 层数 / 隐藏维 / 头数 | 卡数与 GBS | 同时掉卡 | SOFT / ResiHP / NCCLX 起点 TP×PP×DP | Chameleon 起点 |
|---|---:|---|---|---|---|---|
| g6b7 | 6,870,802,432 | 32 / 4096 / 32 | 64 / 256 | 1、2、4、8 | 2×8×4 | 1×8×8 |
| g13b | 13,118,515,200 | 40 / 5120 / 40 | 128 / 512 | 1、4、8、16 | 2×8×8 | 1×16×8 |
| g30b | 30,345,082,880 | 48 / 7168 / 56 | 256 / 1024 | 1、8、16、32 | 4×8×8 | 1×32×8 |

采用自定义 Dense GPT 配置，随机初始化。MHA，头维 128，FFN 4H，GELU，带仿射参数的 LayerNorm，学习式绝对位置嵌入，不共享输入输出权重，线性层无偏置。词表填充至 51200，使用包内的 [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json)。序列 2048，MBS 1，种子 1234，BF16，SP 关闭，梯度重叠和编译关闭，全层重算，dropout 0.1。不写检查点。学习率由 1e-5 余弦衰减至 1e-6，无预热，三个规模分别衰减 92、164、308 步。64/128 卡不设 NCCL_MAX_NCHANNELS，256 卡设为 16。

四仓 `burst_v5.json` 的 SHA-256 为 `452b107c9bf618cc8b0589e9a55e56e9694cfde0ade622119433df0f85585bd7`。64、128、256 卡的 S1 分别击中 rank 9、17、33。多卡档从列表 8–15、40–47、72–79、104–111 开始取对应数量的物理 rank。每个用例独立启动。训练 6 步，在第 7 步按步骤 4–6 耗时中位数的 0.20239074186485384 倍发出同步故障信号，通信安全点退出。中断部分不计入有效样本，重放第 7 批，8、9 步记余波，10–12 步测稳态，CV 超过 3% 逐步延至最多 15 步。故障后各系统按原生策略恢复，不强制使用 CPU 预测布局。

## 运行前

在 zz-login02 按外部 START 运行单安装到新目录。使用 tmux，每次输入本轮获准的 RUNNING 作业号，多作业逗号分隔。运行器仅对点名作业选节点，检查 Slurm 在用节点、黑名单与 check_idle.py。只在现有分配内启动 step。不得提交新作业、取消整作业、复用输出目录或清理其他用户文件。每个阶段先执行 `df -h /public/home/qianyj1` 并检查至少 30 GB 可用。输入端保留原 14B 共享缓存、原 Qwen3-8B tokenizer、node0 校验回执与已验证的 RCCLX 私有库。只有样本生成需要解码旧语料。新缓存分模型独立发布，所有系统读取同一模型的一份缓存。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs/gpt_v5a &&
df -h /public/home/qianyj1 &&
sha256sum -c SHA256SUMS &&
ls -l gpt_tokenizers/gpt2/tokenizer.json ../check_idle.py ../soft_samples_14b_s1234_n192000_v1/cache.json ../soft_chain_20261214_p1/node0-check/verified.json ../rcclx_lib_de5d524cbd/prefix/lib/librccl.so ../rcclx_deps_90d3d747b6/deps_v1/lib/libzstd.so /public/home/qianyj1/yuhui/models/Qwen3-8B/tokenizer.json &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 &&
python3 -B soft/scripts/gpt_matrix.py --model g13b &&
python3 -B soft/scripts/gpt_matrix.py --model g30b
```

## 推荐执行顺序

使用默认 `best-each` 保留四家各自最好的候选。每个规模 6 项准备与 16 个独立正式实验，三档共 48 项正式实验。prep 依次是 samples、cal、sync、smoke、t0、t3。cal 各需 2、2、3 节点，sync 各需 4、4、6 节点，smoke 是 2 节点缩层双故障，t0 在正式规模测 20 步，t3 在 CPU 生成四份表。实机必须使用同模型新标定，T3 不放行时停止，禁止复用 CPU 假设或 Qwen 表。

```bash
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --only soft_S1,rh_S1,ch_S1,nx_S1 --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g6b7 --only soft_S2,rh_S2,ch_S2,nx_S2,soft_S4,rh_S4,ch_S4,nx_S4,soft_S8,rh_S8,ch_S8,nx_S8 --execute
```

```bash
python3 -B soft/scripts/gpt_matrix.py --model g13b --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g13b --only formal --execute
```

```bash
python3 -B soft/scripts/gpt_matrix.py --model g30b --only prep --execute &&
python3 -B soft/scripts/gpt_matrix.py --model g30b --only formal --execute
```

建议按节点数分配准备阶段。可用 `--only samples,cal,sync,smoke` 先做小规模工作，获得完整分配后用 `--only t0,t3`，再用 `--only formal`。同一模型每项仅跑一次。已有成功结果不重复运行，失败的正式项可在检查日志后用例如 `--only rh_S8 --retry 1 --execute` 加原始 `--model g13b` 重新运行。重试使用新目录。准备阶段失败时要检查哪项缺失，不能用已有错误回执放行。默认 tag 为 v5a。

各系统调优时 16 个用例的纯 12 步训练合计约 59、79、178 分钟，未计准备阶段、容器启动、队列、Chameleon 预计算、额外稳态步和失败重试。以训练控制器实测为准。优先核验 13B ResiHP 的 S8、S16 显存和 30B 四端首例。

## 非对称布局压力测试

若研究布局选择对吞吐倍率的影响，可在全部命令显式加 `--layout-policy soft-favorable`。此组有意采用 SOFT 最快、基线较慢的可行起点。ResiHP 与 NCCLX 各用 TP8×PP4×DP2、TP8×PP8×DP2、TP8×PP8×DP4，Chameleon 各用 TP1×PP32，SOFT 保持原选择。独立的目录和报告标记用于防止两种结果混用。不能用此组代替各系统独立优化的主结果。两种策略任选其一即可。已有通过校验的共享样本时跳过 samples。

## 数据回传

逐项报告和日志在上级目录 `g5_v5a_best-each_reports` 中，按模型和用例分开。另保留各模型相应的 `g5_v5a_best-each_模型_t3/tables`、t0 回执、标定库和 sync 证据。原始产物目录可在对应的 source.txt 查看。非对称组把 best-each 改为 soft-favorable。汇总可在本地将回传报告目录作为第一个参数运行。

```bash
df -h /public/home/qianyj1 &&
python3 -c 'import shutil,sys; sys.exit(shutil.disk_usage(".").free < 30000000000)' &&
python3 -B soft/scripts/gpt_results.py ../g5_v5a_best-each_reports --output ../g5_v5a_best-each_figures --no-plot
```

保留 `measured.csv`、`replay.csv`、`speedups.csv` 与 `layout_policy.txt`。绘图环境安装 Matplotlib 3.7+ 后去掉 --no-plot，另选新输出目录。主表建议以 first12 固定步数比较，full 保留扩展步结果。缺测、失败和污染均留空。下排用每个规模最大掉卡档在窗口 T 中点注入一次，T 为 2 h、1 h、45 min、30 min。若 h 为信号前作废耗时，w 为信号至恢复提交加两步余波，吞吐为 `((T/2 − h) Q0 + 3 GBS + (T/2 − w) Qpost) / T`。半窗不足时留空。该回放只描述单次故障窗口，不代表多次故障的长期频率效应。

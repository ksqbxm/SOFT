# SOFT 三规模主链运行单

在 zz-login02 进入本次提交的独立干净工作树。每项先运行 `df -h /public/home/qianyj1`，目标盘剩余不足 30 GB 时停止。只在现有分配内起 step，`check_idle.py` 实测通过后启动。每条 srun 从 /dev/null 读取。中断时在当前前台控制器按 Ctrl+C，只回收本次子进程，禁止取消共享作业。保留全部已有目录。

使用 `python3 -B scripts/chain_suite.py N --commit HEAD_FULL`，N 替换为下表序号，HEAD_FULL 替换为本次发布的 40 位提交号。每项可独立输入作业号，或加 `--jobid` 明确指定。控制器验证干净 HEAD、预演、执行、分阶段检查 SHA-256。无检查点，所有目录新建。前两条主链完成后无需释放 32 节点分配，下一组和 T5 可沿用。

默认根目录为 `/public/home/qianyj1/harry/lxh/e2e_runs`。需要已有的 `soft_chain_20261214_p1/node0-check/verified.json`、`soft_chain_sync14_8cbd981/sync14/library` 和只读样本 `soft_samples_14b_s1234_n192000_v1`。表中 H 是提交号前七位，W 是卡数，前缀 P 表示 `soft_chain_wW_H`。

| N | 分配 | 顺序 | 输出 | 预估 |
|---|---|---|---|---|
| 1 | 2 节点 | 8 层、GBS256 冒烟，两次恢复后确认控制面应答及汇总 | soft_chain_smoke_H | 10 分钟 |
| 2 | 8 节点 | 64 卡 t0 → 92 步参考链 → CPU T3 → A-11-w64 → B-11-w64 | P_t0、P_ref、P_t3、P_main | 65–90 分钟 |
| 3 | 16 节点 | 128 卡 t0 → 164 步参考链 → CPU T3 → A-11-w128 → B-11-w128 | P_t0、P_ref、P_t3、P_main | 100–145 分钟 |
| 4 | 32 节点 | 256 卡 20 步 t0 | P_t0 | 7–12 分钟 |
| 5 | 1 节点纯 CPU | 256 卡四条路径并行，均为 600 秒 | P_t3 | 5–15 分钟 |
| 6 | 32 节点 | A-11 → B-11 | P_g1 | 约 2 小时 |
| 7 | 32 节点 | A-22 → A-33 | P_g2 | 约 2 小时 |
| 8（可选） | 32 节点 | T5，A-11 前四项，每 600 秒一次 | P_t5 | 46–55 分钟 |

新冒烟沿用受控的第一次重排。10 秒内完成 TCP 端点交换，验证两次退出及 rank 0 停车、应答。正式路径读取本提交和本规模 t0 的 `dp_sync.json`，验签后只用离线决策，在线重算仅观察。T5 读取 A-11/600 的前四项，无在线重算。每条链按 [v2 随机流](handoff_faults_v2.md) 选择当前训练卡。学习率与参考链对齐见[训练合同](handoff_gbs1024.md)。

## 交接与续跑

- t0 及参考链各回传其目录下的 `t0-14b.tar.gz` 或 `reference-14b.tar.gz` 和对应校验文件。M1、同步标定与布局均在 t0 包内。参考链逐步 loss 在 `reference.json` 的 `intervals` 中。
- T3 与 T5 使用根目录下同名的 `.tar.gz` 和 `.tar.gz.sha256`。主链每条完成后立即在组目录生成独立同名包与摘要。包含测量和汇总，失败时附对应 rank 错误片段。无需传原始大日志。
- 每条链可运行 `python3 -B experiments/e2e_eval/chain_report.py RUN` 复算。详见[测量字段与计费](e2e_chain_schema.md)。
- 如某组中途停止，进入同一工作树使用 `scripts/chain_run.py main`，传入原规模的 `--world-size W --paths ROOT/P_t3/report --smoke ROOT/soft_chain_smoke_H`，另选未存在的 `--output soft_chain_新名称`。用 `--only 序列名` 单跑，或指定原组的 `--group 1` 或 `--group 2` 并加 `--resume-from ROOT/P_g1` 或 `--resume-from ROOT/P_g2`。小规模续跑省略组号。ROOT 为上面的绝对根目录。只跳过通过提交号、样本、表、逐卡记录与归档摘要复验的完整链。

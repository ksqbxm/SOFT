# SOFT 64 卡 A-11-w64 消融

仅跑 8 节点 × 8 卡，Qwen3-14B、TP4×PP8×DP2、GBS256、MBS1、MTTI 2400 秒，按 v2 流注入 8 次单卡故障。L0 和 L1 放弃故障卡所在的整个 TP 组，L2 只重排受损段。L3 直接复用 64 卡主实验 A 链，不在本分支重跑。三档均需新结果。

| 级别 | 参数 | 处理方式 |
|---|---|---|
| L0 | `drop_group_heuristic` | 固定整组退役规则，按启发式重分层 |
| L1 | `drop_group_planner` | 同样退役整个组，限定 TP4 搜索 |
| L2 | `flex_heuristic` | 分解受损段为可用 TP 组合，使用固定启发式 |
| L3 | 无 | 主线完整 SOFT |

## 运行

在 zz-login02 的 tmux 内进入本次消融提交的干净工作树，先替换下面的 FULL_SHA 和 JOBID。每次启动前确认 `/public/home/qianyj1` 可用空间至少 30 GB。第一条测试命令需要两个节点，后三条各使用八个节点，复用已有分配，只启动自己的 step。每项通过后再继续。

```bash
df -h /public/home/qianyj1
python -B scripts/chain_suite.py 1 --commit FULL_SHA --jobid JOBID
python -B scripts/chain_suite.py 2 --commit FULL_SHA --jobid JOBID --ablation drop_group_heuristic
python -B scripts/chain_suite.py 2 --commit FULL_SHA --jobid JOBID --ablation drop_group_planner
python -B scripts/chain_suite.py 2 --commit FULL_SHA --jobid JOBID --ablation flex_heuristic
```

- 两节点冒烟必须使用当前 SHA。三档共享这一次冒烟以及原 `soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json`。DP2 文件 SHA-256 固定为 `f0bc7faeb1dfc94ddfbd4367c99b8c1778cb66622e0a705aa8ea11225779325e`，并检查提交号、样本缓存指纹和 SHA256SUMS。
- 每档独立使用 CPU 生成 T3。在 `/public/home/qianyj1/harry/lxh/e2e_runs/` 下生成 `soft_chain_w64_<短提交>_<档名>_t3.tar.gz` 和校验文件。通过门槛后才会启动故障链，产物在 `soft_chain_w64_<短提交>_<档名>_main/A-11-w64.tar.gz`，另附 SHA-256。
- 启发式先定布局，再按主线的 64 卡外部预留、1 GiB 恢复余量和稳态门槛检查，安装阶段按 24.82 B/参数计。以表内 `recovery_limit_bytes` 为准。若选定布局越界，保留被拒绝的布局与峰值，后续事件标为 `not_run`，不搜索替代布局。T3 报告中的 `gate_ok` 为 false，`report/chain_summary.json` 记录 `status=infeasible`、`phase=preflight`、`infeasible_at_event` 和原因。打包校验后结束该档，未提交任何训练步。损坏文件、版本不符或其他校验失败仍报错。
- 迁移沿用 `2a29498` 的 32 MiB 分波、完整 SELF 分片复用和源分片末次读取后释放。生产训练仍禁用 split。L0 的旧记录在第 63 步、即第 8 次恢复报提交成员异常，尚无证据认定为 OOM。L2 的旧版第 4 次恢复出现 OOM。两次均不能作为成功结果。[旧 CPU 预测](chain_ablation_cpu.md)仅供历史对照。

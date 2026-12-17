# SOFT 64 卡消融运行单

正式消融使用 8 节点，每节点 8 卡。使用 Qwen3-14B、40 层、TP4、PP8、DP2、GBS256、MBS1、MTTI 2400 秒。每档执行一次 CPU T3 制表和一条 `A-11-w64` 链，含 8 次单卡故障。L3 引用 670779a 成功完成的主实验 A 链。不要单独运行不带 `--ablation` 的第 2 项，该命令会启动完整主实验。

## 1. 启动前

在 zz-login02 进入此次消融提交的干净工作树，沿用主实验的容器和共享目录。使用已有分配，控制器会检查设备空闲。每项开始前确认 `/public/home/qianyj1` 剩余至少 30 GB。保持原始目录不变。

## 1.1 放行证据

- 在本次消融提交上跑一次两节点冒烟，两条待补链共享该提交的冒烟结果。旧版冒烟未覆盖分波传输和提前释放旧训练状态。
- 使用 `soft_chain_smoke_<本次提交前七位>`，复用 `soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json`。DP2 文件 SHA-256 必须为 `f0bc7faeb1dfc94ddfbd4367c99b8c1778cb66622e0a705aa8ea11225779325e`，提交号、样本缓存指纹和 SHA256SUMS 均须通过检查。
- 退役、WORLD、串行子组预热计时互斥，关闭延后 abort。三档使用各自当前版本 T3。不能引用旧并发预热的 T3 或其他消融档位的表。

## 2. 补跑未完成的两档

在对应的已有分配内依次执行，每项通过后再进行下一项。第一项使用两节点，后两项各使用八节点。每条消融命令自动重建 T3。已完成的 `drop_group_planner` 和主实验原始包保留，比较恢复耗时时注明实现版本。若比较要求三档使用同一迁移实现，可在相同提交另跑 `--ablation drop_group_planner`。

```bash
commit=$(git rev-parse HEAD)
python -B scripts/chain_suite.py 1 --commit "$commit"
python -B scripts/chain_suite.py 2 --commit "$commit" --ablation drop_group_heuristic
python -B scripts/chain_suite.py 2 --commit "$commit" --ablation flex_heuristic
```

### 恢复显存

`f98dbb5` 的 flex 第 4 次故障后，rank 1 在 `_extract_segment_payload` 拼接分片时申请 746 MiB，设备仅余 724 MiB。按日志中的容量、空闲量和 PyTorch 保留量估算，分配器外占用约 28.24 GiB。drop 第 63 步的控制器日志只说明提交 rank 集合不完整，缺少逐卡异常，不能据此确定 OOM。

链式迁移按需分配目标，完整本地分片复用存储，跨卡传输每卡每波最多 32 MiB。仅重建副本提前释放旧梯度，在最后一次读取完成后释放源分片。64 卡按初始规模预留 29 GiB 分配器外开销和 1 GiB 余量。按 63.984375 GiB 设备计算，预测恢复峰值上限为 33.984375 GiB，实际设备容量更小时取更严上限。稳态上限仍为 29.6 GiB。

下表是 CPU 预测，实际放行以本次 T3 和设备容量为准。两档使用冻结故障序列、校验过的 cal14 逐层开销和失败运行保存的 DP2 标定回放。flex 的 8 个目标布局与原 T3 逐项一致。此处未使用完整 sync14 库，结果仅用于核对布局和显存。旧版[CPU 对照](chain_ablation_cpu.md)仅作历史记录。

| 策略 | 通过事件 | 旧恢复峰值 GiB | 新恢复峰值 GiB | 最终活动卡 |
|---|---:|---:|---:|---:|
| `drop_group_heuristic` | 8/8 | 57.40 | 31.24 | 32 |
| `flex_heuristic` | 8/8 | 41.26 | 20.48 | 56 |

## 3. 验收与回传

每档独立保存 T3 包、主链包及对应的 `.sha256`。主链包内含 `run/chain_summary.json`、决策表、在线复算、逐卡测量和运行证据。失败时保留 `failure_excerpt.json`、缺失 rank 的原始日志和逐卡事件。检查 `recovery_hbm` 的分配器外开销及 `recovery_waves` 的暂存峰值。中断只在前台控制器按 Ctrl+C，不取消共享作业。

交接时保留包含档位的父目录，避免三份同名主链包互相覆盖。L3 读取 `soft_chain_w64_670779a_main/A-11-w64`。测量字段、验算和打包规则见[主链测量约定](e2e_chain_schema.md)。

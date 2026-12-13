# 14B 梯度同步补测

本项独立运行。原先固定在 `75c136c` 的两段命令和原始 E1 库均保留。准备好新提交的独立干净工作树，在 zz-login02 使用同一个至少 4 节点的现有分配。预计共 30–55 分钟，约 16–29.3 卡时，另计首次索引构建和排队。先核对 HEAD，再从新工作树根目录执行。

```bash
(
set -eu
df -h /public/home/qianyj1
git rev-parse HEAD
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_sync14 --only sync14 --calibration-root /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_p1/cal14/library --build-missing-index --checked-run
cd /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_sync14
sha256sum -c sync14.tar.gz.sha256
)
```

输入已有作业号。控制器检查空间至少 200 GB、目录全新、工作树干净、实测空闲节点数、数据集扩展和输入标定库。记录索引缓存路径和键后才允许补建。自动先预演，所有 srun 通过 DEVNULL 读取空输入，等价于 `< /dev/null`。只启动已有分配中的 step。中止请在前台按 Ctrl+C，仅清退本次子进程。不要取消共享作业。失败时保留失败阶段包与日志片段，使用新的根目录重试。

## 配对设计

固定 4 节点 32 卡，14B、GBS32、每副本 16 个微批、MBS1、seq2048、全重算、BF16，编译、梯度重叠、Megatron 诊断计时器和 profile 关闭。每次 10 步，先正序再反序，各 2 次。副本 0 一直是 TP8×20 层 / TP8×20 层，rank 0 是首段 TP leader。副本 1 按下表变化。数字表示 TP 宽度 × 层数，首段含 embedding，末段含 lm_head，每个 TP 组均限制在节点内。

| 组 | 副本 1 | 用途 |
|---|---|---|
| control | 8×20 / 8×20 | 同构对照 |
| narrow | 8×20 / 4×9 / 1×3 / 1×3 / 2×5 | 拟合 |
| holdout | 4×9 / 2×5 / 1×3 / 1×3 / 8×20 | 独立留出 |

## 测量与标定

- 每步开头先排空 GPU，做一次 WORLD barrier，再排空并记录起点。在当前设备流上记录进入 `finalize_model_grads` 及首次 `_finish_ready_sync_plans` 完成全部 post 事件等待之后的两个标记。梯度缩放和临时张量清理位于第二个标记之后。若出现提前派发、零计划、跳步、缺卡或错误批量则拒收。
- 以每张卡相对共同起点的 CUDA 事件时间计算，逐步暴露时间近似为最晚完成时刻减最晚进入时刻，保留两个对应 rank 和各卡局部跨度。最早到达者等待其他卡完成反向的时间不会被整段计为新增通信。各卡硬件时钟互不相减，barrier 返回偏斜仍会引入误差。
- 步长取对齐后进入 train_step 到 training_log 返回并排空 GPU 的各卡最大墙钟。该探针会改变步间衔接，配对组使用同样的测量开销。此步长用于对比诊断，正式链路继续使用原提交间隔。每次仅取 4–10 步的中位数，再取两次重复的中位数。保留全部 10 步。
- 以 narrow 减 control 的暴露增量作为拟合目标。直接将总步长差当作同步代价会混入计算、流水和边界收发变化。按原 E1 的计算和边界系数调用 planner 的跨布局同步模型，用二分法求有效带宽。增量非正或无法辨识时保留报告，拒绝发布新库。holdout 仅报告预测与测量误差，不参与拟合。
- 单独输出 `sync14/library/`，保留模型和硬件指纹、原始库摘要、三个观测值及拟合量。仅 `provenance.cross_layout_sync` 变为 `measured_14b_dp2`，`comm.gradient_bytes_per_s` 为拟合结果，不能当作链路峰值。一般 DP 梯度同步仍为先验，向 DP8 和其他布局外推时须复核。检查留出误差后再决定是否以新库重做 T3。

回传 `sync14.tar.gz` 及同名 `.sha256`。重点查看 `sync14/report.json` 的逐步记录、step_delta_s、exposed_delta_s、先验及留出误差，`sync14/raw/组名/r1或r2/rank-编号.json` 的原始计时，和 `sync14/library/` 的标定 JSON。

## 同构 DP 校验

同构对照中两个副本的 TP 和层边界完全一致，模型跨布局项为零。以每轮第 4–10 步的暴露时间中位数再取两轮中位数作为 DP2 的实测暴露。用 `baseline_sync_s = rho_sync × c_sync_s` 单独做预测校验。14B 的 E1 单副本校准没有提供普通 DP 实测值，当前 c_sync_s 默认为零。报告给出先验减实测的有符号误差和相对误差。实测包含梯度打包、窗口调度、归约和完成等待，不能等同于纯 RCCL 内核执行时间。

`092c56d` 的 `sync14/report.json` 已包含两轮 `runs.control[*].exposed_s`、`summary.control.exposed_s` 和 `summary.control.prior.baseline_sync_s`。可直接复算，无需重复训练。后续拟合在同一报告中另列 `dp_control`，即使窄段拟合因增量不可辨识被拒绝，控制组校验仍保留。校验结果不写回普通 DP 先验，不改变跨布局带宽拟合。

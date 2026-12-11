# 256 卡方案 C 原子评测 · v4

本分支是 SOFT、Ckpt-Restart、Chameleon 和 ResiHP 的合同源。SOFT 启动前两种方法，另两仓读取相同的 spec，交回各自的实测记录。字段合同见 [spec.schema.json](contracts/v4/spec.schema.json) 和 [measurements.schema.json](contracts/v4/measurements.schema.json)。[样例 spec](contracts/v4/examples/spec.json) 和 [样例 measurement](contracts/v4/examples/measurements.json) 使用合成数据。

## 本地入口

在仓库根目录运行。输出目录必须是仓库外尚未使用的绝对路径。以下 PowerShell 例子只生成并预览命令，不连接 Slurm 或设备。

```powershell
$E = 'experiments/e2e_eval'
$OUT = Join-Path ([System.IO.Path]::GetTempPath()) ('atomic256-' + [guid]::NewGuid())
python "$E/eval.py" generate --output-dir "$OUT"
python "$E/eval.py" run --manifest "$OUT/manifest.json" --method soft --model 14b --case single_gpu --dry-run
python -B -m pytest -q "$E/tests/test_atomic256.py::test_soft_14b_single_gpu_gate"
```

聚合和跨仓验证使用 Python 3.10+ 和 `jsonschema>=4.18,<5`，绘图另需 matplotlib。两份 schema 放在同一目录即可离线解析相对引用。独立验证也可使用带依赖元数据的脚本。

```bash
E=experiments/e2e_eval
uv run "$E/validate_contract.py" spec "$OUT/configs/soft-14b-single_gpu-r0/spec.json"
uv run "$E/validate_contract.py" measurements "$EXTERNAL_MEASUREMENT"
python "$E/eval.py" import-measurements --manifest "$OUT/manifest.json" --input "$EXTERNAL_MEASUREMENT"
python "$E/eval.py" simulate --manifest "$OUT/manifest.json"
python "$E/eval.py" report --manifest "$OUT/manifest.json" --no-plots
```

去掉 `--no-plots` 生成 PNG/PDF。系统不转移 Windows 生成的绝对路径，正式实测需在共享挂载生成相同合同。单次运行的原始证据由 `parse --run-dir` 重算。聚合输出根目录的 `measurements.json` 保存已采集的四系统记录，缺测覆盖及投影明细在 `simulation/` 中，单次导入只接受一个测量对象。生产结果用 manifest 的精确路径定位；人工查找最近目录请按 `st_mtime` 排序。

## 工作负载和边界

每节点 8 卡，总数 256，MBS=1，BF16，2048 序列，split 为 98,1,1。数据路径、tokenizer、种子、模型结构、优化器和容器详见生成的 spec。SOFT 和 Ckpt 的 8b、14b、32b 分别使用 4×4×16、4×8×8、8×8×4 的 TP×PP×DP，GBS 为 256、128、64。8b 关闭重算，另两档采用 full/uniform/1。外仓申报实际并行拓扑，保持 GBS 不变。四系统使用固定的 18 步学习率衰减和训练数据构建长度，以便比较不同物理停止步数。

| 运行 | 数量/方法 | 物理停止步 | 原子观测 |
|---|---:|---:|---|
| 三模型 no_fault | 3 | 5 | 预热 1–2，平均 3–5 得到 t0，采集启动和退出 |
| 三模型 single_gpu 及 14b 另外三类故障 | 6 | 7 | 第 3 步开始前注入，4 预热，平均 5–7 得到 t_post |
| 14b continuous4 验证 | 1 | 18 | 第 3/7/11/15 步开始前注入，各段第 2 个普通步起参与比较 |

每方法恰好十次，repeat_id=0。各模型完整的投影物理轨迹在每份 spec 的 `contract.continuous_trace`。外仓逐字复制 `contract` 和 `workload_id`；本协议的指纹是 `sha256(json.dumps(value, sort_keys=True).encode("utf-8"))`，使用 Python 标准 JSON 默认分隔符。spec 的 `faults[].inject_step` 为论文步号，`iteration` 是已完成步数。观测窗只含已核实的普通提交，恢复、跳步、重放不充当稳态。单故障的首段 `window_iterations=[]`、`t_s=null`，由独立 no_fault 补足参照。14b 连续物理 rank 为 22、39、64、101。Ckpt 活动卡依次为 128、64、32、0，第 15 步开始前带证据中止时，进度停在 14。

## 采集和共享检查点

`lifecycle.init_s/teardown_s` 使用监督器观测首个训练启动至 ready、末次提交标记至进程退出的单调时钟，分辨率受 0.1 秒轮询与共享文件可见性影响。排除巡检与离线解析。阶段 `t_s/save_s` 以秒计；恢复条目中的 `wall_s` 包含检测与恢复，SOFT 到首个有效恢复提交，Ckpt 到新 attempt 的 ready。`decision_s/comm_rebuild_s/state_transfer_s/restart_init_s/load_s` 分别保留可验证的阶段证据，加载包含在恢复墙钟内。SOFT 检测为注入到恢复 setup 的同进程间隔。不能独立测量的阶段留 null。步骤保存 loss、计时与数据证据；峰值显存以字节计。SOFT 的 split 门禁核对所有初始 rank 的 RCCL INIT 日志，以及每次恢复后活动 rank 的新通信器日志。

每模型唯一写入者为 Ckpt no_fault 的 iter 2。来源保存完成的 tracker、每个 TP/PP 的非空 shard 清单与文件元数据指纹、生产 run、模型/数据指纹、两个完整 GBS 的样本摘要和一次保存耗时。故障运行先校验已发布来源，独立执行两步预热，再核对样本与模型并只读恢复模型、优化器、调度器和 RNG。检查发现不一致即停止。重放保留 attempt 和数据证据，计入耗时但不计新增工作。

## 半模拟与报告

对 600、1800、3600、7200、30960、78480 秒逐档计算。单故障从故障开始观察 Δ，连续故障含一个初始区间和四个故障后区间，共 5Δ。端到端总时间为同方法、同模型独立 no_fault 的启动时间 + 观察窗 + 退出时间。恢复计入观察窗。Ckpt 主表摊销 T_save/20，每次命中活动卡增加 10 个恢复后步时的预期重放。短验证按真实 iter 2 快照计算实际重放。

连续故障投影仅从相同模型、方法、布局和适用 MTBF 的 no_fault 与 single_gpu 取成本。每次实际命中使用单故障恢复墙钟，稳态步时按首次故障后活动卡数 / 当前活动卡数缩放。SOFT 按可行恢复覆盖所有幸存卡的假设计算，Ckpt 根据完整副本与固定 GBS 决定活动集合。外仓在 single_gpu 记录中声明 `continuous_policy.rule=all_survivors`，或提供 `rank_trace`、四个事件后的 `active_after` 和连续轨迹的 `trace_hash`。缺少适用规则、恢复重叠、缺测或 OOM 保留状态和空值。Chameleon 仅在其声明的 `applicable_intervals_s` 上投影。14b 实测验证点单列在 `continuous_validation.csv`，包含活动卡数、恢复耗时、步时及同一短段墙钟下的进度误差。

平均有效 tokens/s 用新增样本的 loss-mask token 数除以总墙钟。每幸存卡指标使用分段积分的幸存卡秒。分配 GPU-hours 始终按初始 256 卡乘墙钟计算。ETTR 为新增提交数 × 本方法无故障纯计算步时 / 总墙钟。恢复后保持率比较相同保存口径下的稳态吞吐；无故障开销比较等量工作的稳态步时与扣除保存后的 Ckpt 普通 Megatron 步时。`timeline.csv`、`segments.csv`、`loss.csv` 及恢复表保留各自证据。`monotonicity.csv` 逐基线、MTBF、场景和指标列出 8b/14b/32b 的原始加速比、相邻差及 pass/fail/insufficient_data/not_applicable。单次重复不绘制误差条。

## 后续实机入口

首项门禁为 `soft-14b-single_gpu-r0`。实际运行入口为 `eval.py run --manifest ... --method soft --model 14b --case single_gpu`。通过后按 manifest 运行其余配置；每个模型的 Ckpt no_fault 须先于其故障运行。留存每次独立 run 目录。

默认查询当前用户 RUNNING 作业，过滤节点数低于 32 的作业，按节点数降序、再按数值 JOBID 降序选择。用 `srun --overlap` 在分配内每节点调用指定 check_idle.py，排除黑名单，仅接受第二列精确等于 TRUE_IDLE 的节点。从合格节点中取字母序前 32 个，下发同一节点序列。没有合格作业或节点不足会输出 blocked。dry-run 使用离线占位主机。

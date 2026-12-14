# SOFT v2 跨仓交接与公平性检查

SOFT 正式实验从 `73e562e` 分出 `fix/soft-eval-v2`。Chameleon 和 ResiHP 的维护者各自在新目录生成配置。四个系统（含 checkpoint restart）采用相同初始 8b/PP4 层区间 `[0,10) [10,20) [20,30) [30,36)`，故障后稳态窗口均为 `[5,6,7]`。

| 维护方 | 同步内容 |
|---|---|
| Chameleon | 同步环境和 Docker 传参、初始切分、D 与实际 Δ_N。重新生成配置并更新 `contract_source_sha256`。以 Git 中的 LF 字节计算源码摘要。测量顶层写入 `initial_layer_ranges`，按实际运行声明 `applicable_intervals_s`。 |
| ResiHP | 同步写死的 ENV 和 docker `-e` 两处列表，在运行日志核对编译、wave 和 split-group 的四个变量。同步初始切分及测量字段；导出原 `resihp` 和新增的 `method=ckpt_restart, producer=resihp` 两种实测。提供同配置 no_fault 的保存耗时（秒）、故障后步时、活跃 rank、可用间隔和实际提交证据。 |
| SOFT 导入 | `initial_layer_ranges` 采用二维半开区间数组。旧记录缺切分或切分不符时，报告列入 `baseline_layout_exclusions.csv`。用第 1 批 runbook 的 import-measurements 命令导入。 |

`workload_id` 只摘要 `contract()`。该函数排除 TP/PP、层区间、运行环境和单次运行选择的 D；工作负载中原有的参考间隔集合、故障轨迹和窗口定义保持一致。新 spec 单独记录区间、环境和两个间隔，并纳入 `config_id`。因此相同的 workload_id 仍须核对初始切分。8b@256 当前 atomic 选择 TP4×PP4，而 `TOPOLOGY_256` 为 TP8×PP4；第二阶段开始前须统一。

## 消融分支变基

正式实验以修复分支为准。`exp/ablation-256-atomic` 之后变基到修复分支，按以下内容逐项解决冲突并重跑对应测试。

| 文件或模块 | 合并时保留的两侧行为 |
|---|---|
| config.py、launcher.py、entrypoint.py | 消融方法选择、容器命令及观测钩子；v2 环境、初始切分、正式启动校验和 argv 证据。 |
| parse_logs.py、evidence.py | 消融的运行身份与恢复证据；v2 时钟、首步、缺失 loss 和阶段归属。 |
| simulate.py、atomic_projection.py | 消融分组与配对；v2 的绝对吞吐、checkpoint 来源、Young 间隔、闲置卡及按 D 配对。 |
| nonuniform_feature.py、nonuniform_recovery_engine.py | 消融已有的策略选择；v2 的 require/build、MTTI 和同一套校准指纹。 |
| training_nu.py | 消融已有恢复分支及证据；v2 初始化完成后的启动检查。后续恢复路径改动按批次整合。 |
| 对应测试 | 同时运行 e2e、消融、planner、nonuniform 和 recovery_semantics，保留各自的状态覆盖、摘要、日志及投影断言。 |

## 梯度重叠的公平性检查

**四方正式评测统一关闭跨副本梯度同步与反向计算的重叠。** [S15 原始对账](soft_eval_v2_s15.md)在 level 2、逐卡 timer、9/9/9/9 层的诊断环境中取第 6–10 步。SOFT 从 2.739772 s 降至 2.272197 s，ckpt 从 2.377320 s 降至 2.146982 s。两边都关闭时相差 125.215 ms。该差值含节点及 profile 差异。另两个系统只有实现核查，没有开关两组实测。

| 系统 | 正式设置 | 检查点与证据 |
|---|---|---|
| SOFT | 关 | [评测参数](../experiments/e2e_eval/config.py)传入 `--nonuniform-overlap-grad-reduce off`。核对实际 `overlap_grad_reduce=False`，无故障、单卡故障和两项固定布局使用同一设置。恢复步按长期分配执行，检查样本与一次有效提交。 |
| ckpt | 关 | [Megatron 参数](../Megatron-LM/megatron/training/arguments.py)的 `--overlap-grad-reduce` 是启用项。正式命令不传该参数，实际值须为 False。仅 S15 诊断显式开关，诊断不写盘，正式 ckpt_restart 仍保留保存与重启。 |
| ResiHP | 等效关 | 复现版 `8a7397d` 和复查版本 `52f868b` 的 `resihp/qwen.py`，反向 hook 仅累积 FP32 梯度，优化步骤再按逻辑分片做阻塞 all-reduce。`resihp/measurements.py` 明确记录 `gradient_sync.overlap_backward=False`。 |
| Chameleon | 等效关 | 复查版本 `35e716e` 的 `src/chameleon/runtime.py` 和 `rerouting.py` 均在流水线结束后调用 `_complete_update`，其中 `_reduce_gradients` 按组异步发起并等待。通信之间可并发，未与反向计算重叠。 |

### 启动与退出检查

四方都应在单独运行、背靠背用例、失败重试和内部重启时检查端口分配与退出回执。首节点直接用 TCPStore 监听端口 0，成功后通过网络传递实际地址并收齐确认。不要先探测空端口并关掉监听，也不要依赖固定基端口加次数。每次运行隔离会合标识，确认所有节点本次进程已退出、监听已释放后再继续。只处理本次启动的进程和容器。SOFT 的[复核路径](soft_eval_v2_resihp_holdout.md)见运行手册，其他仓库需另行提供对应证据。本次未修改外仓。

### NFSv3 负缓存与跨节点会合

集群 sync14 的 holdout/r1 在两台客户端先查到文件不存在后，发布端在同一秒内写完端点。根据集群排查，目录时间戳的精度不足以使客户端重新查找该文件，等满 600 秒才失败。即使写入经过 fsync 和原子 rename，先前的负缓存仍可能有效。以下为本地源码静态复查，其他三个仓库由各维护方修改和实测。

| 系统及检查版本 | 维护者需复核的位置 | 整改和验证重点 |
|---|---|---|
| SOFT | `experiments/e2e_eval/store_launch.py`、`launcher.py`、`entrypoint.py`、`atomic_checkpoint.py`、`nfs.py` | 标定、sync14、SOFT 和原生重启共用 TCP 端点交换。检查 ready、故障请求、末步提交、快照、tracker、分片与退出回执。链式阶段同步使用 PrefixStore。 |
| ResiHP `0c9dd09` | `resihp/rendezvous.py` 12–46、70，`resihp/cluster.py` 239、283，`scripts/launch_dcu.sh` 147–153、191–205、245 | 同时替换 endpoint.json 和 head_ip 轮询。对 released.json 和各节点 cleanup 采用原子写入，检查进程退出与端口释放。 |
| ckpt `63addc0` | `resihp/rendezvous.py`、`resihp/cluster.py` 275、323，`scripts/launch_dcu.sh` 171–177、196–203、257–271、311，`resihp/component_clock.py` 65–66、96–119 | 同步修复 ResiHP 的启动和退出流程，还要覆盖 M3 的 clock_endpoint.json。检查 ckpt_io.py 的重启 index 和所有分片，接收端须核对代次、迭代号与完整性。 |
| Chameleon `40ee10c` | `src/chameleon/cluster.py` 70–83、226–245、365–375、412–442，`scripts/atomic_launch.py` 64–117，`src/chameleon/eval_run.py` 183、213、557 | 在创建 TCPStore 之前就有控制器端点及认证文件会合。通过受保护的控制通道分发认证材料，禁止密钥进入命令行和日志。检查 train-ready、terminal-commit、pending、shutdown。runtime.py 每步的同名回复也有旧版本风险，适合随控制连接返回或用唯一代次文件。 |

- 启动时把首节点地址和本次身份交给全部 agent。首节点保持实际监听，使用独立 TCP 通道传送端口。记录每个节点从开始接收到拿到端点的本地耗时及首节点收齐确认的耗时，不跨机相减。SOFT 冒烟两者都必须在 10 秒内，节点缺失、身份不符、超限均不能放行。
- SOFT 对仍需跨机的文件标记先写临时文件、fsync、原子替换，在 1.2 秒后异步创建并移除同目录唯一哨兵。写端被杀时回调可能来不及执行。读端在可写的本次运行目录中，缺失满 2 秒后每次重试前创建并删除自己的唯一临时文件，限时后报出路径。此前归档、只读输入禁止写入，超时停止。不要修改共享挂载参数、删除原证据或把缺失数据当成零。
- E1 的完成标记由控制器在训练 step 结束并校验逐卡 profile 后发布。sync14 逐卡文件和链式报告在 step 结束后核验，不用空文件或进程退出码替代测量。续跑只复制合格的 control/r1 与 narrow/r1，`sync14/reused.json` 记录来源和 66 个文件摘要。
- 各仓验收需覆盖先查不到再同秒发布、首个端口忙、并行启动、身份不符、缺一节点、发布端提前退出、连续重启及恢复后提交。确认失败会在截止时间内停止，回执来自同一代，清理只触及本次资源。

### 每次正式对照均需核验

- 保留仓库提交号、工作树状态、实际 argv 和有效参数或等效调用路径。跨副本梯度归约、段边界 P2P 重叠、段内 TP 通信须分别核对。对照设置只涉及第一项。没有同名开关的系统按实际同步时机记录，不能填成做过 A/B。
- 统一初始 8b 切分 10/10/10/6、GBS、样本、故障轨迹与稳态窗口。正式运行关计时器、关 profile，32 卡无故障取 3–5 步，单卡故障后取 5–7 步。以有效提交间隔和全局 samples/s 对账，另列活跃卡和闲置卡。确认故障到提交的 wall 与抵扣一次正常步后的 net。
- 含诊断开关、未命中校准库、缺少正式提交证据的 SOFT 测量不进入正式比较。校准和 S15 保留各自的采集设置。ResiHP、Chameleon 只读复查，跨仓交付需保留正式运行来源，未测项留空。[本轮运行手册](soft_eval_v2_resihp_holdout.md)列出独立阶段与产物。

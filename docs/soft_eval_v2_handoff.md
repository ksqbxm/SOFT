# SOFT v2 跨仓交接 · 第 1 批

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

集群校准和 S15 诊断返回后，再填预测误差和正式验收表。校准夹具仅用于 CPU 测试。

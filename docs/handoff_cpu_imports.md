# 无设备容器中的 CPU 入口检查

## 事故与范围

SOFT `75c136c` 的 T3 在没有可见 DCU 的容器中启动约 7.5 秒后退出，状态码 134。现场堆栈显示，导入 `flash_attn_2_cuda` 时原生初始化调用 `getCurrentDeviceProperties`，随后进程收到 SIGABRT。Python 的 `except ImportError` 拦不住进程中止。关闭训练里的 FlashAttention 开关也无法阻止模块顶层加载扩展。

从 `experiments/e2e_eval/chain_planner.py` 导入布局类时，Python 会先执行父包 `megatron.core.__init__`。旧版父包会导入张量并行、分布式训练等模块。T3、P3 CPU 回放共用这条路径。`sync14` 的训练需要 GPU，但前置校验和拟合使用无设备容器，也要分别验证。只在没有安装 FlashAttention 的机器上通过测试，不能证明部署镜像可用。

## 三套基线的只读核查

下表基于本机源码和固定版本的导入路径。未执行其他仓库的代码，未在集群镜像验证，未修改任何基线。三套基线的受查 Python 源码均未发现直接导入 FlashAttention。动态执行的外部入口仍可能间接加载它。

| 基线与提交 | 受查路径和结论 | 维护建议 |
|---|---|---|
| ResiHP `0c9dd09` | `resihp/plan.py` 导入 `planner/{dp,pp,tp}.py`，规划与 `parallel/` 训练实现分开。`scripts/run_recovery_matrix.py` 和 `scripts/report_recovery.py` 入口未见设备初始化。`resihp/atomic_traces.py` 的 `published_weak_trace` 会另起进程导入指定 SOFT 工作树的 `weak_scaling`。 | 保持规划模块独立，避免在包初始化时引入 `qwen_worker`、`parallel` 或 `recovery`。更换 SOFT 工作树后单独冒烟验证轨迹子进程。 |
| Chameleon `40ee10c` | `src/chameleon/planner.py` 的估算路径未见直接设备初始化。**重点检查样本导出**。`eval_cli.py` 的 `eval-export-contract` 调用 `eval_data.py:114–144`，后者通过 `runpy.run_path` 执行 SOFT 的 `pretrain_gpt_nu.py`，会导入 `megatron.core` 和 GPT 模型，具备同类风险。仅导入 CLI 不会覆盖这条延迟路径。`eval_cli.py:11` 还经 `eval_data` 提前导入 torch。 | JSON 工具可直接从 `eval_io` 导入。若在无卡环境导出样本，将参数与数据集构建从完整训练入口拆出，并核对依赖包的初始化。另查 `eval_config.layout_costs` 的 meta 模型构建路径。单独导入 torch 不代表已触发设备访问。 |
| ckpt `aab2667`，独立工作树 `codex/ckpt-restart-v1` | `scripts/run_ckpt_matrix.py` 的 `ckpt_io.check_space` 和 `scripts/report_ckpt_restart.py` 的投影入口未见直接设备初始化。`ckpt_training.fixed_plan` 与 `start_run` 分离。`ckpt_projection.preview` 另起解释器读取固定 SOFT `fa70f212` 的 config、evidence、report、simulate、atomic_projection，核对这五个文件未见训练框架导入。 | 保持 checkpoint 读写与模型构建在训练侧。升级 SOFT 引用时验证投影子进程，不能只测父脚本。 |

## 修复与验收

1. 从 CPU 入口逐层跟踪父包初始化、函数内导入、`runpy` 和子进程。布局、代价、配置、合同及 JSON 处理仅依赖 CPU 所需模块。训练运行时、分布式执行器、设备属性读取和加速扩展推迟到确需它们的工作进程内。
2. 在正式运行前，用相同容器镜像、源码、工作目录和 Python 搜索路径，每个 CPU 入口各起一个全新进程。Slurm 计算 step 采用 `--gres=none`，令 `ROCR_VISIBLE_DEVICES`、`HIP_VISIBLE_DEVICES`、`CUDA_VISIBLE_DEVICES` 均为空。使用 `< /dev/null` 或等价的 DEVNULL。不要向 CPU 任务分配 GPU。
3. 每项先只加载实际需要的模块，覆盖延迟导入。建议分别检查 ResiHP 的 `resihp.plan`、`resihp.eval` 和轨迹模块，Chameleon 的 `chameleon.planner`、`chameleon.eval_cli` 和导出依赖，ckpt 的 `resihp.ckpt_projection`、`resihp.ckpt_measurements` 和投影子进程。导入时不启动训练、建组或模型计算。检查进程退出码和已加载模块，保留镜像、提交、入口、异常栈及退出码。失败时停止正式运行。
4. CPU 回归测试用隔离子进程模拟“包存在、加载即失败”，给 `flash_attn` 和 `flash_attn_2_cuda` 放置一旦导入即写标记并非零退出的测试包。另用对照子进程确认测试包能被发现且拦截生效。目标入口必须正常退出且无加载标记。测试包只用于测试。再用真实镜像做无卡冒烟，保持 GPU 训练侧的原始实现和实验开关。

## SOFT 复验路径

`scripts/batch4_cluster.py --checked-run` 先渲染命令，再对所选阶段逐个执行无设备容器冷导入。单独的 `--dry-run` 只渲染，不执行。T3 和 P3 CPU 各有一次检查，sync14 在首个训练 step 前检查校验与拟合两个入口。每项的 `preflight/import-入口名.log` 应有 `CPU import OK`。失败时保留该文件和退出码，不提交正式 step。

离线规划从 `experiments.e2e_eval.planner_cpu` 访问与训练端相同的源码。两个入口的 Python 类由各自的模块加载，跨入口传递布局和参数时使用序列化字段，避免混用两个模块的类实例作为字典键。模型指纹、硬件指纹和已有 E1 库的校验规则均保留。

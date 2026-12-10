# Chameleon Qwen3端到端评测升级计划与最小可行PP选择

版本：2026-12-10 v1。状态：仅交付指令，当前未修改外部仓库。

配套：[SOFT主计划](soft_e2e_eval_plan.md)、[ResiHP计划](resihp_e2e_eval_plan.md)。本文件可独立交给Chameleon仓库agent，A节公共合同不可省略。最新PP选择规则取代早期固定PP默认。

## A. 三份计划共同遵守的完整实验合同

### A.1 来源、优先级与交付边界

合并原始soft_e2e_experiment_plan.md、已接受的主实验计划、外部基线升级指令及最后的Chameleon最小可行PP修正。用户后续要求优先于原始文档的旧模型、64卡默认值和预期性能。

当前只交付三份计划文档。SOFT分支exp/paper-eval，未来实现目录experiments/e2e_eval/；两个外部仓库只给指令，不切分支、不改代码、不启动实验。未来各自在feat/dcu-multinode之上建立feat/e2e-qwen3-eval。所有阶段保留用户已有修改，不自动提交、推送或申请集群资源。

不得修改SOFT核心恢复代码。用户已允许实验入口的观测包装，但必须保持原函数参数、返回值、异常、调用次数和计算通信语义。外部基线升级自己的模型、数据、配置及必要状态兼容，不移植SOFT恢复算法。当前tiny模型结果不能替代正式模型结果。

### A.2 公平性、差异与确认规则

正式对比对齐初始总卡数64/128、硬件和容器、完整模型结构、词表/padding、序列长度、精度与优化器、数据集/split/sample顺序、GBS、物理故障序列和测量口径。GBS在故障后仍保持。

不强制相同TP×PP×DP，也不要求外部基线支持TP。Chameleon可以TP=1的DP+PP正式参评；外部每副本microbatch数按GBS和DP计算，不强制16。故障后活动卡数可以不同，必须记录幸存、活动、闲置卡数与布局。

对其他不可运行原因，记录证据并向用户说明解决方案。不能自行换数据集、缩小模型/序列/GBS、换精度、替换恢复语义。允许在上述合同不变时尝试方法自身合法并行策略。实际OOM纳入汇总，不删除不利结果；预测不满足显存不能标作实测OOM。不能预设SOFT获胜、加速比单调增长或四次故障必定成功。

### A.3 集群、容器及环境

128卡默认：16节点×8卡；64卡兼容：8节点×8卡。标称64 GiB、实际约63.98 GiB HBM，以设备探测为准。记录实际torch、HIP/DTK、RCCL、网络插件和镜像身份，不凭镜像名宣称版本已经验证。

镜像：

~~~text
42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146
~~~

使用已有allocation，每节点一个任务和一个容器，节点内8个训练worker：

~~~bash
srun --jobid="$JOBID" --overlap -w "$NODELIST" -N "$NNODES" --ntasks-per-node=1 ...
docker run --rm --init -e PYTHONUNBUFFERED=1 \
  --shm-size=64G --ipc=host --network=host --ulimit memlock=-1:-1 \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --group-add video --group-add render --privileged \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /public/home/qianyj1:/public/home/qianyj1 ...
~~~

所有环境变量传入容器：

~~~bash
export PYTHONUNBUFFERED=1
export LAUNCH_BACKEND=torchrun
export NU_DISABLE_SPLIT_GROUP=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1"
export NCCL_PXN_DISABLE=0
export NCCL_PLUGIN_P2P=ib
export NCCL_SOCKET_IFNAME=eno1
export GLOO_SOCKET_IFNAME=eno1
export NCCL_NET_PLUGIN=shca
export RCCL_PXN_GPU_BALANCE=1
export SHCA_DEBUG_MASK=0
export SHCA_CMR_LOG_LEVEL=1
export UCX_IB_NUM_PATHS=1
export NU_RECOVERY_WAVE_MB="${NU_RECOVERY_WAVE_MB:-64}"
export NU_RECOVERY_SYNC_WAVES="${NU_RECOVERY_SYNC_WAVES:-0}"
~~~

SOFT/Ckpt使用镜像Python执行python -m torch.distributed.run，显式配置nnodes、nproc-per-node=8、node-rank、master-addr/port。不能因通用模板而替换已验证运行时。任何torchrun入口都export LAUNCH_BACKEND=torchrun；遇到RANK=-1或tp group=-100先检查它，不做库内env-restore补丁。

外部基线可保留controller/agent机制，控制器放计算节点node0，可与agent共用容器。控制地址来自node0的eno1，不是登录节点IP。本机device-index不能用global rank替代；保留已有TCPStore与HIP/RCCL建组兼容策略。

预检节点数量、设备、端口、共享代码/数据/输出路径、镜像和参数合法性。清理仅针对当前run拥有的容器、进程和Slurm step，不取消整个allocation或杀其他作业。

### A.4 三档模型与真实数据

| 档位 | L | Hidden | FFN | Heads | GQA groups | KV channels | SOFT/Ckpt初始TP×PP | 128卡DP/GBS | 64卡DP/GBS |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 8b Small | 36 | 4096 | 12288 | 32 | 8 | 128 | 4×4 | 8 / 128 | 4 / 64 |
| 14b Medium | 40 | 5120 | 17408 | 40 | 8 | 128 | 4×4 | 8 / 128 | 4 / 64 |
| 32b Large | 64 | 5120 | 25600 | 64 | 8 | 128 | 8×4 | 4 / 64 | 2 / 32 |

档位名称不是精确参数量，报告实际参数统计。32b废弃52 heads，显式kv_channels=128，其Q投影宽度8192，K/V宽度1024；不能用hidden/heads推导head_dim。

SOFT/Ckpt公共参数：

~~~bash
--use-mcore-models --transformer-impl local \
--no-persist-layer-norm --no-data-sharding \
--seq-length 2048 --max-position-embeddings 2048 \
--position-embedding-type rope --rotary-base 1000000 \
--swiglu --normalization RMSNorm --disable-bias-linear --qk-layernorm \
--untie-embeddings-and-output-weights \
--group-query-attention --num-query-groups 8 --kv-channels 128 \
--attention-softmax-in-fp32 \
--no-masked-softmax-fusion --no-gradient-accumulation-fusion \
--bf16 --micro-batch-size 1 --context-parallel-size 1 \
--eval-iters 0 --log-interval 1 \
--tokenizer-type HuggingFaceTokenizer \
--tokenizer-model /public/home/qianyj1/yuhui/models/Qwen3-8B \
--data-path /public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document \
--split 98,1,1
~~~

模型目录用于tokenizer，不要求加载8b权重；默认随机初始化，不能用该目录8b config覆盖14b/32b结构。关闭CUDA Graph、VPP、CP>1和distributed optimizer；不额外引入sequence parallel或未经确认的优化。32b默认selective recompute，E2E_RECOMPUTE=0关闭并记录；8b/14b默认关闭。外部使用等价模型语义，不要求接受Megatron CLI字符串。

SOFT/Ckpt初始GA=16、GBS=16×DP，恢复后GBS不变；外部MBS=1，均匀DP下GA=GBS/DP。

其余默认沿用已检查日志：seed1234，Adam，betas=(0.9,0.999)，eps=1e-8，weight_decay=0.01，lr=1e-5，min_lr=1e-6，cosine，warmup_iters=0，clip_grad=1，init_std=0.02，attention/hidden dropout=0.1。不得只把某个baseline改成其他Qwen常用默认。RMS epsilon、vocab padding、loss mask、master/gradient/moment精度等由SOFT最终有效配置导出，外部逐项匹配；参数初始化seed和语义必须记录，不假设不同框架相同seed产生相同tensor。

同一sample ID须对应相同tokens、labels和loss mask，含文档拼接、EOS/padding、split和样本顺序。可以生成共同只读token缓存，保存来源bin/idx/tokenizer摘要、生成版本、seq/split/seed、ID与内容摘要，缓存仍写仓库外。不能重新分词得到不同数据或换随机token。实际有效token按loss mask计数，序列位置token=sample数×2048另列口径。

### A.5 故障映射、场景、重复与测量窗口

物理rank=初始node_index×8+local_device。保存节点顺序、物理设备、初始rank、副本、TP/PP位置，以及每次恢复后的逻辑rank/worker generation。SOFT/Ckpt用副本连续排列；Ckpt显式--use-tp-pp-dp-mapping，SOFT生成等价v2 layout。默认Megatron排列不能保证示例rank跨副本。

| case | 模型 | 物理故障集合 | 128/64卡物理幸存数 |
|---|---|---|---|
| no_fault | 三档 | 无 | 128 / 64 |
| single_gpu | 三档 | [13] | 127 / 63 |
| same_node_double | 14b | [12,13] | 126 / 62 |
| cross_node_double | 14b | [13,29] | 126 / 62 |
| node_failure | 14b | [8,9,10,11,12,13,14,15] | 120 / 56 |
| continuous4 | 三档 | 四次各一个不同设备 | 最多保有124 / 60 |

cross_node_double在SOFT参考14b布局跨副本；外部不同布局仅要求同一物理事件，不重新挑目标以强制跨其副本。保留卡数为物理上限，实际参与训练数以日志为准。

连续trace由统一fault_seed=1234、SOFT初始参考副本顺序轮转、每副本内确定性随机采样生成，排除node0和已失败卡。生成一次明确rank序列供所有方法导入，实际列表/摘要为准，不依赖其他语言重算随机结果。示例[13,29,45,61]只作映射fixture；32b/64只有两条初始副本，轮转选择不同设备。已退出分配设备上的后续事件记no_active_target，不重新选卡。

禁止杀node0的rank0–7以保护store/controller。统一故障边界是已提交step之后、下一步之前。SOFT用原生os._exit(0)，外部可保留SIGKILL，报告退出机制差异。节点故障指该节点八个训练进程移除，不声称主机掉电、任意mid-step硬件掉卡或网络链路故障已验证。

| 模式 | 触发点 | 用途 |
|---|---|---|
| smoke | 完成第3步后 | 仅启动/注入/恢复冒烟，不进入正式统计 |
| formal single | 完成第30步后 | 已有稳态窗口及checkpoint |
| formal continuous | 完成第30、50、70、90步后 | 四次连续故障 |
| no_fault | 无 | t0；Ckpt额外测保存成本 |

完成第n步指已提交逻辑进度n，下一步为n+1。Ckpt重放不能再次触发已执行事件，event_id跨attempt持久化。单故障默认到41步、连续到101步；不足窗口则延长或标incomplete。每个稳态阶段取10个有效普通step的后5个均值，排除恢复、回滚重放、跳步和异常；保存成本单独计时但端到端统计必须计入。NaN/Inf或不足有效步不能当成功。

正式重复3次，默认相同模型seed和trace，测运行波动，不宣称覆盖所有随机故障分布。额外fault seed单列测量，不把不同trace混成同一个样本。

### A.6 全部实验轴及图表

7.2.1单故障：
- 14b四种故障，Δ=1800s。
- 三档模型single_gpu，Δ=1800s。
- 14b single_gpu，Δ={600,1800,3600,7200,30960,78480}s，即10min/30min/1h/2h/8.6h/21.8h。

7.2.2连续故障：
- 三档模型continuous4，Δ=1800s。
- 14b continuous4，Δ={600,1800,3600,7200,30960}s。
- 默认W=5Δ，故障位于Δ、2Δ、3Δ、4Δ，初始区间用t0。单故障窗口从故障开始，W=Δ。

每world-size每方法基础矩阵是3无故障、6唯一单故障、3连续故障；重叠轴去重。SOFT/Ckpt的Δ无关测量可复用；Chameleon的策略依赖D时必须测对应策略，不跨D静默复用。

输出故障类型/模型规模/间隔的samples/s与tokens/s柱状图，相对无故障吞吐、指定基线加速比、连续实验累计有效token和阶段吞吐曲线，以及卡数、显存、恢复阶段、保存/加载/重放成本表。输出状态覆盖表，不只展示成功结果。保留逐重复CSV/JSON及汇总均值、样本标准差、n；单次无误差条。图为PNG/PDF。每alive-GPU吞吐若报告应单列，不能冒充总吞吐。

### A.7 正确计时与半模拟

现有SOFT的fault_detected在world rebuild/planner之后打印，elastic recovery complete又可能早于catch-up结束，不能把两者差值直接当完整净恢复时间。

观测注入入口、recovery entry/return、原生complete、step start/commit、有效样本high-watermark、checkpoint start/end、load ready、进程退出。每rank独立JSONL，进程内monotonic_ns计时；不同主机perf_counter不可相减。跨重启总停顿由持续监督进程统一时钟测量并记录采集/传输口径。

保存T_recovery_wall、T_recovery_net、catch-up有效工作、决策、建组、一致性、迁移、等待、保存、加载、重放、显存。SOFT无回滚需有提交进度证据，缺字段不能直接填0。

文档兼容公式：
~~~text
Steps_k = max(0, floor((Δ_k - T_rec_net_k - T_rollback_k) / t_k))
AvgSamplesPerSecond = sum(Steps_k * GBS) / W
SequenceTokensPerSecond = AvgSamplesPerSecond * 2048
~~~

若恢复区间R内已完成q个新的有效step，等效净损失=max(0,R-q×t_k)。区间总量可用等效公式，细粒度累计曲线按实测提交时刻回放，不能提前记账；保留R/q证据，不重复扣catch-up。回滚重放不是新增进度。

Ckpt回滚步数=故障前high-watermark−加载进度，优先用实际重放成本，否则用恢复后步速并标估算。原文(N_ckpt/2)×t0另保留document_estimate列。固定时间间隔不自然保证checkpoint中点，必须标注半模拟重用中点测量、稳态外推假设。

默认端到端结果计入checkpoint成本，纯文档公式也导出。以独立C_save和周期N摊销t_eff=t_compute+C_save/N，或完整trace按事件计入；模式明确且不能重复计费。ResiHP若每步保存则N=1，不能套Ckpt的20。

Abort后新增吞吐为0，之前进度保留；OOM/未运行/缺测的吞吐为空，不当零测量。单段成本超过窗口时完成步数为0；连续恢复跨下一次故障且没有重叠实测时，标超出适用范围，不合成未测恢复。

### A.8 CLI、文件、导入合同与状态

--world-size仅64|128，默认128；--output-dir必填、绝对路径、解析符号链接后仍在仓库外，所有节点/容器可见，默认挂载公共目录下的共享路径。日志、checkpoint、缓存、profile、生成配置、图表和临时文件都进入run目录；Git只收代码、预设、小fixture、测试和文档。

~~~text
OUTPUT/run_id/
  manifest.json
  configs/
  attempts/attempt_id/{controller.log,nodes/,ranks/,events/}
  checkpoints/
  data_cache/
  calibration/
  measurements/{events.jsonl,steps.csv,measurements.json}
  simulation/{per_repeat.csv,summary.csv,timeline.csv}
  figures/
~~~

schema_version=1起步，至少记录run/method/case/world/repeat/seed/fault_seed，源码commit/dirty，镜像/实际runtime，argv数组/环境白名单，完整模型/参数量/精度/优化器/recompute，dataset/tokenizer摘要，GBS/MBS，各代布局/物理placement/trace摘要/D，各阶段步数/样本数/t0/tk/恢复/I/O/回滚/显存，状态/错误/rank/退出码/原始日志位置/清理结果。

时间统一秒、容量整数bytes。事件键含run、attempt、generation、event、rank、sequence，避免重放与多rank重复计数。

| status | 语义 |
|---|---|
| ok | 合同及故障、恢复、稳态证据完整 |
| oom | 实测内存异常，有阶段、设备和日志证据 |
| aborted | 运行中不可恢复，保留已完成量 |
| failed | 程序/通信/数值等失败 |
| incomplete | 日志、计时或有效步不足 |
| blocked | 数据/功能/环境前置条件待解决或待确认 |
| unsupported | 适配能力报告，不能仅因无TP或布局不同使用 |
| estimated_infeasible | 估算不可行，非实测OOM |

导入模型/数据/GBS/world/物理trace/精度/测量语义不匹配时输出具体差异并拒绝静默混合。TP/PP/DP不同允许且公开。基线缺功能时确认修复或升级，不自行跳过、降规格或换tiny模型。OOM在状态表显示，不能参与数值加速比分母。

### A.9 通用验收

CPU覆盖完整配置矩阵、GBS/布局合法性、物理映射、数据sample一致性、故障顺序、重启event去重、日志去重/缺字段/单位、回滚只计一次、窗口边界、Abort/OOM及可手算公式。假进程验证监督状态机、退出码、超时和限定清理，不替代真实多卡验收。

观测包装证明原函数只调用一次，参数/返回值/异常不变，不引入额外collective。运行窄范围测试、Python编译、Shell语法和矩阵dry-run；SOFT新增Python导入按规范uv run isort。工具缺失、命令失败须报告，不能声称已通过。

先小型Qwen数值/恢复测试，再DCU单节点与多节点冒烟，再128卡主矩阵及64卡兼容。检查loss有限、有效optimizer更新、GBS/sample正确、故障worker确实退出、幸存者继续推进、全部状态恢复、峰值显存/活动卡数可追溯及清理成功。代码、CPU、DCU小规模、64卡和128卡验收分别报告。

## B. Chameleon独立仓库升级任务与最新PP选择规则

### B.1 给执行agent的指令与边界

请在chameleon-reproduction执行A节完整合同和本节任务。开始先读仓库规范、检查已有修改，从含DCU多节点支持的feat/dcu-multinode创建feat/e2e-qwen3-eval。此前检查commit为7b55e10，开始时重新核对，不回退已有用户工作。当前主会话只交付指令，不修改该仓库。

目标是真实Qwen3、真实数据、BF16和64/128卡测量。保留TP=1的DP+PP、Decision Center、rerouting/dynamic topology和survivor-memory恢复语义，不新增TP、不调用SOFT planner。进度仅更新已有docs/PROGRESS.md。

用户最新要求：优先选择能在实际约63.98 GiB显存内稳定运行的最小合法PP，尽量避免OOM并获得真实吞吐曲线。先前固定8b/14b PP8、32b PP16的默认已经废弃。PP8/16、PP16、PP32+recompute是优先考察候选，不是硬编码下限，也不是已经验证可行的结果。

### B.2 已检查的代码现状

- ModelConfig支持tiny Transformer字段，CLI/runtime目前dtype只接受float32/float64。
- 模型是nn.TransformerEncoderLayer、GELU与LayerNorm，并非指定Qwen3；旧dropout必须0的约束与公共训练合同需分模型模式处理，不能偷偷改单方法默认。
- 数据是基于sample ID生成的合成token，需增加真实数据实现。
- build_initial_model先建完整模型，worker再截取stage；profile_command和_load_matching_profile也会在单设备构建完整模型。
- 当前recover-demo按一个failure_rank做一次真实kill，虽底层FailureEvent支持worker集合，正式runner仍需扩展多故障/连续链。
- 所有训练参数和AdamW step/exp_avg/exp_avg_sq已有inventory和迁移概念；BF16 master权重等新增状态必须接入。
- 多节点controller/agent、中继、TCPStore、HIP建组兼容已存在；不能退回global rank绑卡或固定8卡NGC环境检查。
- 现有profile和模型identity用于缓存、候选估算；D直接参与Equation 8策略选择，不能跨D无条件复用。
- 过去CPU报告通过不代表已验证真实DCU、32B或128卡。

### B.3 最小合法PP选择算法（必须实施）

对每个(model, world_size, recompute, 数据/优化器合同)独立选布局，不从128卡结果简单比例缩放到64卡。

#### 1. 枚举合法候选

TP=1；按PP从小到大枚举world_size的正因子。DP=world_size/PP必须为正整数，GBS%DP=0，GA=GBS/DP≥1，MBS=1。所有PP stage都需有合法、连续、非空模块划分；不得虚构空stage、少层或复制层以凑PP。

初始均匀DP/PP且每pipeline完整覆盖模型。允许embedding、decoder blocks、final norm、lm_head在合法模块边界分stage；不强制L整除PP，但层和端点模块必须恰好覆盖一次。记录具体stage_modules，不仅记录PP数字。

#### 2. 容量估算和阶段划分

读取实际total/free HBM，计算每stage参数、BF16权重、目标精度master/moments/gradients、endpoint、激活、1F1B在途microbatch、通信buffer和临时tensor峰值。模型metadata和形状可用meta device或纯配置计算，不能为估算先在单卡装完整模型。

连续模块划分采用确定性的容量均衡策略：在固定PP下最小化估算最大stage占用，记录估算组成、预算及选中边界。明显超容量的候选记estimated_infeasible，不占用128卡强行试必失败配置；估算不确定的候选必须实测，不能凭粗略参数量永远排除较小PP。

预留通信和恢复临时内存，记录实际预留项，避免把63.98GiB视作全部可给参数的空间；不得隐藏额外人为预算导致“最小PP”失真。

#### 3. 实际完整训练验证

对最小未排除候选运行真实模型、真实数据完整forward/backward/optimizer更新，充分初始化优化器状态及通信buffer。至少采集10个有效普通step，确认loss有限、GBS/sample正确、allocated/reserved及设备可用内存。初始化结束就退出不能视作训练可行。

失败必须区分：真实HBM OOM、CPU内存、配置/实现错误、通信失败、数值失败。只有真实OOM或可靠容量估算才能作为“显存需要更大PP”的证据，其他错误先修复，不通过不断增大PP掩盖。

训练OOM则清理本次资源，保留完整日志，转下一个更大合法PP；保持模型、数据、seq、GBS、dtype和recompute合同不变。32b默认selective recompute；改变重计算配置要单独config_id，不能隐式变换。

#### 4. 选定、冻结与正式测量

选择经过验证的最小可行PP，而不是挑测得吞吐最高的PP再称“最小”。保存所有较小候选的排除/失败证据。选定布局重复3次，运行故障矩阵，生成真实吞吐曲线。若另做PP敏感性分析，单独标为补充实验。

恢复可能比稳态峰值更高。恢复OOM时保留原配置结果，再尝试更大PP；每个PP属于独立实验配置。若选择更大PP作为正式可恢复配置，必须重测该model/world/D比较组的无故障、单故障及连续故障，不能把小PP的t0与大PP的tk/恢复时间拼在一起。报告“最小训练可行PP”和“已验证故障集合可行PP”的区别。

所有合法PP仍不可运行时，输出已尝试列表与具体证据，向用户确认下一步。不得自动降低数据/模型/精度/GBS。

#### 5. 优先考察配置表

| world | 模型 | 候选PP | DP | GBS | GA=GBS/DP |
|---:|---|---:|---:|---:|---:|
| 128 | 8b | 8 | 16 | 128 | 8 |
| 128 | 8b | 16 | 8 | 128 | 16 |
| 128 | 14b | 16 | 8 | 128 | 16 |
| 128 | 32b | 32 | 4 | 64 | 16 |
| 64 | 8b | 8 | 8 | 64 | 8 |
| 64 | 8b | 16 | 4 | 64 | 16 |
| 64 | 14b | 16 | 4 | 64 | 16 |
| 64 | 32b | 32 | 2 | 32 | 16 |

表只是候选实例；更小合法PP若估算/实测能装下应优先。32b对应selective recompute。PP32对64层约每stage2层只是直觉示例，真实划分还需平衡embedding/lm_head及其他状态。

### B.4 Qwen3、BF16与大模型profile

新增qwen3模型模式并保留tiny旧路径。实现RoPE、RMSNorm、Q/K norm、GQA、独立kv_channels、SwiGLU、无linear bias、untied embedding/output及FP32 softmax。32b严格Q宽8192、K/V宽1024。参数inventory须覆盖所有新权重，移除仅对旧模型成立的bias/位置编码假设。

BF16不是只把model.to(bfloat16)：optimizer master weights、moments、gradient accumulation、loss scaling/归约语义需匹配SOFT有效配置。扩大state inventory、来源追踪、迁移、hash及commit校验，不能迁移权重却重新初始化Adam状态。

只实体化本stage模块。模型结构identity和参数目录从配置/meta tensors构建；单卡profile按模块或stage测量，之后组合估计并在实际pipeline校准。不能把“完整32b单卡profile OOM”当作TP1+PP训练不可能。reference oracle只用于小型Qwen测试。

profile身份包含全部模型参数形状/精度、recompute、序列长度、MBS、硬件与版本，涉及DP/PP/GA的估计参数也要明确标识。禁止复用旧tiny/float32 profile估算新BF16大模型。

对于巨大tensor的通信标定，采用实际可分配的分块/消息规模并记录拟合与实测边界，不在64GiB卡上为标定临时构造多个完整优化器副本。

### B.5 数据、故障与Decision Center

真实数据source按sample ID读取相同tokens/labels/mask，恢复后sample IDs只由committed progress和GBS决定。DP/PP改变不能重复、跳过样本或改变global loss归约。共同数据缓存允许，但必须通过内容对齐测试，不把make_batch的旧合成函数用在正式模式。

新增formal eval runner替代仅单次recover-demo：
1. 根据统一trace将物理设备映射到当前worker identity/generation。
2. 完成指定逻辑step后，在无在途训练通信的安全点构造同一事件的failed_worker_ids集合。
3. 维持原有preview/precompute/真实kill/live-state验证流程，双卡和整节点作为一次事件，连续四次推进generation。
4. 明确记录假设故障预计算发生在何时、用了多少时间/显存，以及是否在测量窗口内。不能免费隐藏前置搜索成本；线上恢复成本与可摊销离线成本分列。
5. Decision Center保留Equation 8自动选择rerouting或dynamic，不强制指定更有利policy；D由调用方显式传入。
6. 用live source map和完整optimizer状态完成原有survivor-memory恢复，不增加controller全模型备份或磁盘fallback来改变方法。
7. 无状态覆盖时记录Abort，实际OOM另列，不能混淆。
8. 每次恢复后重新取得足够普通稳态样本。

D扫描来自A节。相同profile/状态下可复用明确D无关的数据，但若D改变selected policy/布局或恢复过程，需要对应真实测量。允许有证据证明策略和执行配置完全相同后共享测量，manifest列出适用D及证据，不凭假设合并。

### B.6 启动与输出接口

新增eval CLI和保持旧train/profile/recover-demo兼容。计划入口能力：

~~~bash
python -m chameleon eval-config --world-size 128 --model 32b \
  --pp-policy min-feasible \
  --output-dir /public/home/qianyj1/chameleon_e2e/paper128

bash scripts/launch_dcu.sh 16 /public/home/qianyj1/chameleon_e2e/paper128/config.json eval \
  --jobid "$JOBID" --nodelist "$NODELIST" \
  -- --faults /public/home/qianyj1/chameleon_e2e/paper128/faults.json \
  --inter-fault-duration-s 1800 \
  --output-dir /public/home/qianyj1/chameleon_e2e/paper128/run01
~~~

实现时提供完整镜像和A节环境、每节点一个容器，node0控制器和agent协同；--dry-run只渲染命令。所有profile、artifact、state snapshot和日志支持外部绝对路径，修正当前仅相对路径约束，不能写回repo artifacts。大模型正式测量关闭不必要的逐step全量state dump，但不关闭必要的恢复正确性检查；检查开销另记。

统一导出候选PP搜索表、最终布局、sample进度、D、profile hash、cache命中/预计算时间、候选score、选中policy、source map、恢复时间、峰值、状态和资源审计。每布局独立config_id，SOFT导入不拒绝TP1。

### B.7 测试、真机阶梯及交付

1. 模型结构与小型数值：Qwen3 reference、各PP stage、loss/gradient/update，专门覆盖hidden≠heads×kv的32b形状缩小等价案例。
2. BF16状态：master/moments/step完整迁移，初始与恢复后训练连续，依据参考误差设容差，不能盲目放宽旧容差。
3. 数据：tokens/labels/mask逐样本对齐，rerouting/dynamic/连续恢复消费顺序不变。
4. PP选择：合法因子、GBS/DP、非空stage、端点权重平衡、最小可行判定、估算/实测状态区分、OOM后升级及新config_id。
5. 初始化/profile：保证正式路径没有单卡全模型构建；metadata与真实stage参数形状一致。
6. 故障：真实worker kill、多卡同事件、连续四次、generation映射、最后状态副本丢失、OOM/Abort及清理。
7. D敏感：不同D策略选择、缓存身份、预计算计费、禁止跨配置混测。
8. 回归旧tiny与CPU测试；添加新测试到现有regression_runner覆盖矩阵。
9. DCU小规模验证CPU中继不能代替跨机/RCCL；然后真实模型容量搜索、14b/128单故障、全矩阵与3重复，最后64卡兼容。

交付分支diff、模型/数据/精度实现、PP选择工具、64/128启动配置、完整故障runner、统一结果导出、tests及docs/PROGRESS.md。历史CPU1340通过或899单测只属于过去版本，本次结果重新运行记录。

## C. 正式报告必须明确回答

- 本模型/world的最小训练可行PP是多少，较小PP为何被排除，有无实际证据？
- 故障恢复是否需要更大PP，最终比较组是否全部采用同一冻结配置重测？
- 实际DP、GA、stage_modules、allocated/reserved峰值、重计算设置是什么？
- 是否保持Qwen结构、真实数据、GBS、样本及物理故障trace？
- 预计算、profile与训练计时边界是什么，D如何影响policy？
- 是否存在真实OOM、不可恢复状态、功能错误或缺测，它们是否在覆盖表展示？
- 对所有尚不能实验的条件，是否已经向用户说明并确认替代方案，而非自行降规格？

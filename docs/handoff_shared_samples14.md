# 14B 共享训练样本

> 新的 TP4×PP8、GBS 1024 执行方式见[四仓交接](handoff_gbs1024.md)。下文的 128 仍是缓存哈希块大小和旧实验批量。

## 交接

发布目录为 `/public/home/qianyj1/harry/lxh/e2e_runs/soft_samples_14b_s1234_n192000_v1`。请传递该绝对目录和 **cache.json 文件的 SHA-256**。控制器输出的 `CACHE_JSON_SHA256` 即该值。清单自身的 SHA-256 单独用于核对传输。发布成功后，控制器会打印 `CKPT_HANDOFF`，对应当次构建目录下的 `ckpt_handoff.json`。

在干净的 SOFT 工作树上使用现有分配。先执行 `df -h /public/home/qianyj1`，确认可用空间至少 200 GB，再执行 `python3 -B scripts/export_samples14.py --eval-iters 0 --eval-interval 100000`。脚本使用 check_idle.py、预览和两次无设备 CPU 启动。第一次在真实镜像冷导入 torch、GPTDataset 和 helpers_cpp，第二次导出。两次只读挂载 /opt/hyhal，均不映射设备。保留已有目录。从 r3 起自动选择可用的同一编号 N，用于 `_build_rN`、`_build_rN_preview` 和 `.partial_rN`。构建区、预览区、临时缓存和目标目录均不能复用。导出在独立的进程中直接加载 Megatron 的数据集模块，按需编译该工作树的 CPU 索引扩展。导出不修改共享索引。正式目录仅在逐文件复验成功后发布，文件权限 0444，目录 0555。不要在缓存目录写训练状态。验证时在目录内运行 `sha256sum -c SHA256SUMS`。

## 合同

- 四个系统共享同一份已分词的 Alpaca 数据。使用 SOFT 的 Qwen3-8B 路径，校验 [Qwen3-14B 的 tokenizer.json 指纹](https://huggingface.co/Qwen/Qwen3-14B/blob/main/tokenizer.json)。检查同级 Qwen3-14B 目录时，逐字节比较 tokenizer 相关文件，并在 manifest.json 记录每个目录的文件摘要、存在情况和差异。8B 目录是实际数据源，存储目录名不改变 14B 的模型尺寸。TP8 的 padded vocab 是 152576。
- 一次构建 GPTDataset 训练划分，seed 1234，split 98,1,1，seq 2048，额外一个 token 作标签。GBS 128，mbs 1，共 1500 个完整全局批次，192000 行，393216000 个输入 token。每轮约 2552 行，等效约 75 轮。真实 token 数、生成索引的整数轮数和有效标签数见 manifest.json。末轮、文档排列和样本排列使用当前 Megatron 实现。不会拼接旧 t0 前缀。
- `samples.json` 描述五个无 pickle 数组。按只读 mmap 打开。sample_ids.npy 为 int64，行号连续从 0 开始。tokens.npy、labels.npy、position_ids.npy 为 int64，loss_mask.npy 为 float32。后四者均为 [192000, 2048]。训练不再乱序。步 i 从 1 开始，消费半开区间 [(i−1)×128, i×128)。故障恢复重做未提交的步或从检查点回放时复用对应行。各副本按 microbatch 分配在这个区间内连续取样。不要按剩余卡数、进程号或新局部步数重排。
- `effective.json` 的 lr_decay_iters=18 是 ckpt 组件实验的优化器合同，独立于数据集长度，不修改 SOFT 优化器。各基线需接受长缓存的合法前缀并按自己的合同校验模型，不要沿用旧 8B 词表或强制要求缓存长度等于单次实验长度。共享缓存兼容 ckpt 组件读取入口。ResiHP 和 Chameleon 维护者仍应验证各自的 14B 入口。
- `cache.json` 包含数组及元数据摘要、前八条锚点和每个全局批次的 SHA-256。单条证据依次哈希 tokens、labels、loss_mask 的原始 C 序字节。将 [样本 ID, 有效标签数, 内容哈希] 按 ID 排序，对批内列表使用 SOFT config.digest。位置 ID 在导出时逐条验证，因果注意力掩码由读者创建。

## SOFT 验收

对于经 experiments/e2e_eval/launcher.py 和 entrypoint.py 启动的 14B TP8×PP4、GBS128 运行，启动前复验清单并写 shared_samples.json。训练集按全局样本 ID 读取只读行，验证和测试集不变。实际提交的输入端证据沿用原记录位置，parse_logs.py 在计时外核对每步内容和顺序。错误将导致 batch_verified 为 false。将来从其他入口发起链式运行时，也要接入同一读取器、交接值和提交检查。

历史 t0 不重跑。导出前按重试编号从大到小检查 `soft_chain_20261214_t0_14b_rN`，最后检查原目录。只接受同一 measurements 目录内成功的 14B t0.json 与完整的 events.jsonl，要求 20 个全局批次的 2560 个样本 ID、步号和内容摘要有效。自动查找时跳过空文件、失败运行和残缺记录。没有可用证据时，原生 2560 行 CPU 重建对照标记为 `reconstructed_no_historical_events`。

可用 `--t0-events /public/home/qianyj1/harry/lxh/e2e_runs/soft_chain_20261214_t0_14b_r2/t0-14b/soft-14b-no_fault-r0/measurements/events.jsonl` 指定历史记录。指定路径无效时直接报错，不切换其他运行。t0_diff.json 和 manifest.json 会记录实际选中的路径、事件文件 SHA-256 和差异统计。

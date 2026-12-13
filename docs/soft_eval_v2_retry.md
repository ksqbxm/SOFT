# 阶段 A 补跑与新工作树预检

四包 SHA-256 与交接值一致。S15 SOFT on/off 与 C5 32/64 的 rank 0 均在首次构建索引时缺少 megatron.core.datasets.helpers_cpp。四次使用各自输出下的 data_cache。随后 ckpt off 的 rank 0 实际执行 g++ 编译 helpers.cpp，后续 ckpt on 与 B7 成功。不能据此假设另一个新工作树已有扩展。

## 只补缺失的四项

在新的干净工作树中、原有 8 节点分配内运行。下列命令显式允许在输出缓存路径和实际 GPTDataset 键之后，由训练 rank 0 构建缺失项。去掉 `--build-missing-index` 则遇到缺失会报错并禁止写入。只想检查计划可把 `--checked-run` 改成 `--dry-run` 并另取目录名。

```bash
python3 -B scripts/batch4_cluster.py /public/home/qianyj1/harry/lxh/e2e_runs/soft_retry_A_20261213 --only s15,c5 --soft-only --build-missing-index --checked-run
```

- 新建输出及预演目录，强制空间和实测空闲节点检查，预演后用与训练相同的容器和工作树执行一次单节点预检。在 `preflight/helpers.log` 查来源和结果。导入失败才在当前工作树的 Megatron-LM/megatron/core/datasets 下执行 make -B，再用新进程验证来源和两个入口。失败时不启动训练。扩展由 Git 忽略，不复制另一工作树的二进制。
- 共享索引位于 `/public/home/qianyj1/harry/lxh/e2e_runs/data_cache`。检查每次 `attempts/0/ranks/rank-0.log` 的 `GPTDataset cache` 行，记录命中状态、目录、真实键和策略。20 步 32 卡的两组训练请求 640 个样本，两项 14 步故障运行分别为 448 和 896 个，键通常不同。相同键的构建串行运行，避免同时启动多套首次构建。仅索引缓存共享，实验输出和归档不复用。
- 新生成的正式 SOFT 与 ckpt spec 均用共享目录且仅允许命中。正式运行前须先准备相同样本数、数据、tokenizer 和切分的缓存。历史 spec 仍按运行级路径回放，不能从目录名推断历史命中。其他控制器可在相同训练容器和 PYTHONPATH 下先执行 `python3 experiments/e2e_eval/dataset_helpers.py`。
- C5 保留正常的跨卡峰值汇总，去掉 B7 的存储跟踪、弱引用和逐阶段内存打点。故障恢复步和紧接的普通步额外记录 `log.*` 子区间，区分学习率规约、all_reduce、item、interval elapsed 和 barrier、timer 汇总等。在进程内用单调时钟重建嵌套关系，不能把父子区间直接相加。开销与 Python 调用路径有关，不能替代 GPU 内核轨迹。输出依次为 s15.tar.gz、c5.tar.gz 和各自的 .sha256。未要求重跑的 ckpt、groups、B7、校准均不启动。

## 跨仓依赖

| 系统 | 新工作树风险和检查 |
|---|---|
| ckpt | 与 SOFT 共用 Megatron GPTDataset、helpers_cpp 和索引。原生启动的编译发生在前面四项失败之后。保留共同的前置检查。 |
| Chameleon de35f3a | src/chameleon/eval_data.py 的 _build_reference 在 SOFT 镜像加载 pretrain_gpt_nu.py 并构建 GPTDataset，导出时同样需要 SOFT 的扩展及共享索引。先在该参考工作树和镜像执行上面的检查，核对缓存键。训练读取已导出的数组，验证 cache.json、样本次序、形状和摘要。 |
| ResiHP 8a7397d | resihp/eval.py 及 eval_inputs.py 从外部 samples.json、effective.json 和 NumPy 文件读入，校验样本与来源。该消费路径不构建 GPTDataset，无直接 helpers_cpp 依赖。交接时显式指向共同的只读导出目录，不能把 GPTDataset 索引当作样本数组。 |

仅检查交接代码，未改动外部仓库。新工作树的样本导出、训练、恢复需分别核对。没有在本地模拟 DTK 集群编译成功。

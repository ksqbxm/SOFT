# 异构恢复训练语义修正与验收

本次修正针对 `pretrain_gpt_nu.py` 的 iteration 边界故障恢复。恢复动作不是
训练步；全局 batch、已消费样本游标、优化器状态、学习率进度必须连续。

## 修正

- hcu TransformerConfig 缓存绑定 args、不可变 layout 和 config class。
  拓扑改变时重新构造配置，不复用或原地修改 donor 的旧配置。
  配置容器与 model-provider 两条入口均在重建前校验完整 TP/PP 层布局。
- 全部副本重建时，完成迁移后按 NORMAL 角色训练同一个尚未消费的窗口。
  禁止全员零梯度更新。部分副本重建仍由健康副本覆盖完整窗口，其他副本
  参加梯度同步并执行相同更新。
- 无异步 donor 传输的路径统一刷新 rerun/timer 的通信组；重建后的模型
  重新绑定 optimizer loss scaling、timer、梯度同步与 finalize 回调。
- stub RETIRE 重新分配剩余副本的 microbatch，保持原全局 batch；executor
  在销毁旧世界前拒绝改变 batch 的目标。相应 stub 预期结果已更新。
- 所有恢复角色复用启动时 materialize 的数据集，只重建 sampler/iterator。
  游标必须指向准确的下一窗口，不再向下取整重放已消费样本。
- 随机模型重建前后保存／恢复 torch CPU、device 和模型并行 RNG tracker，
  同时继续恢复 scheduler、iteration 和累计 FLOPs。

## 已执行的 CPU 验证

结果：30 passed。Python 语法、isort 导入排序与 git diff 空白检查均通过。

```bash
python -m pytest -q tests/unit_tests/recovery_semantics
```

测试从生产文件加载原始函数定义，避开会初始化 GPU 的 hcu 导入链；通信与
模型构建的替身仅用于编排测试。它们不能代替 GPU 集成测试。

覆盖：

- 7 个 surviving rank 的 PP4/2/1 配置刷新，含 model=None、配置容器两种入口；
- 全量重建、部分重建、RETIRE、无需迁移的 RECONFIGURE 的角色／通信组；
- 重建不推进样本游标、不调用 optimizer.step，保持 scheduler 和 RNG 状态；
- 单次与连续故障的 batch 守恒；single/cyclic sampler 的样本窗口连续性；
- 全量／部分恢复和 RETIRE 的分副本梯度累积，经过生产 finalize 的全局归一化，
  与无故障 CPU 模型的梯度、loss、参数、Adam step/一阶与二阶动量逐步对照；
- 真实 migration planner、张量切片和 landing：TP2/PP2 → TP1/PP4、PP2、PP1，
  包括 decoder、embedding、final norm、output，列／行分片、stride-3 与复制参数；
  MODEL、FP32 MASTER、Adam moments 对齐，并核对落地后的下一次 Adam 更新。

## 硬件验收（尚未执行）

当前执行环境 `torch.cuda.device_count() == 0`，无 `/dev/kfd` 或 `/dev/dri`。
原有 nonuniform 测试在加载 TransformerEngine 时报告 `No HIP GPUs are available`。
因此不能将 CPU 通过表述为 DCU 端到端通过或长期 GPT loss 收敛认证。

在具备 8 张 DCU 的原训练环境中，先执行原有迁移／分布式数值测试：

```bash
source requirements/env.sh
export PYTHONPATH="$PWD/Megatron-LM:$PWD/Megatron-Bridge/src:$PYTHONPATH"
export LAUNCH_BACKEND=torchrun
python -m torch.distributed.run --nproc-per-node 8 -m pytest -q \
  tests/unit_tests/nonuniform/test_nonuniform_parallel_recovery.py \
  tests/unit_tests/nonuniform/test_nonuniform_parallel_recovery_stub_golden.py \
  tests/unit_tests/nonuniform/test_nonuniform_parallel_distributed.py
bash exp/test/calibration-e2e/run-e2e.sh
```

最终收敛验收需要同 checkpoint、同 seed、同数据窗口和全局 batch 的无故障／
故障配对训练，覆盖 PP4/2/1 全面重排和连续故障。先在 dropout=0 下对齐迁移
前后参数、master、moments、step、scheduler 和恢复首步样本，再比较多步梯度、
参数增量和 loss。BF16 改变规约次序允许数值偏差，不能允许丢样本、重复样本、
额外 optimizer step 或学习率进度错位。开启 dropout 的跨拓扑逐元素随机掩码
一致性不由本次 CPU 验证保证；也未验证任意训练中途崩溃／回滚恢复。

## 恢复传输 wire 路径真机验收（2026-09，bug #12 结案）

`tests/unit_tests/nonuniform/test_nonuniform_recovery_exec_distributed.py`
已在 8 张 DCU（torch 2.10 + RCCL 2.22）上通过：世界重建（rank 0 静默后
七幸存者 PrefixStore 重会合）+ 生产调用序列（全员 DONOR 批先发，重建 rank
补 SELF/INTRA_REPLICA 批）+ 全部四种迁移态（model/master/exp_avg/exp_avg_sq）
字节级 oracle 校验。此前的"多源拼装分片数据损坏"为测试脚手架缺陷，不是
执行件缺陷：

- oracle 种子用了 `hash()`：torchrun 不固定 `PYTHONHASHSEED`，每个 worker
  的 oracle 不同，跨 rank 字节比对必然失配（self 段因同进程而"正确"）；
- `state_keys` 用了 rank 局部源集合：换了 stage 的 rank 丢失接收计划，
  `build_recovery_transfer_handle` 现以 `_validate_state_key_schedule`
  拒绝这种契约违背（生产入口 `prepare_recovery_transfer` 派生的全局
  schedule 不受影响）。

控制变量矩阵（批次序倒换 / 单批 / 取消直接视图 / 取消恢复流 / 生产
`env.sh` 的 NCCL 调优）均字节级通过，流生命周期疑点（方向②）排除。

# 5f79750 恢复传输完成边界修复

后续 `dc6d0f1` 的同步运行仍出现恢复 P2P 超时，异步运行由用户手动停止。
本页记录原完成边界修改；当前 64 卡诊断步骤见 [最小波次诊断补丁](recovery_wave_diagnostics.md)。

## 证据与范围

输入是 `soft_5f79750_bug_report.log`，运行环境为 64 卡 Hygon DCU、
PyTorch 2.13.0、HIP 7.2.26365、DTK 26.10、RCCL 2.27.7，
故障配置为 `fault_single_r13.yaml`。用户提供的 PyTorch 构建提交为
`87817c6beaf87d3c5b62f72e540aeb9d114536c8`。

- 63 个存活逻辑 rank 均记录了 `donor_complete`，48 个健康 rank 已进入梯度同步。
- 受损副本的可解析 Python 栈已进入 `training_nu.py:2378` 的重建调用，
  同时恢复组仍有 `COALESCED` 工作超时。
- 日志明确设置了 `LAUNCH_BACKEND=torchrun`。没有发现 OOM 或 `RANK=-1` 特征。
- 用户提供的容器源码表明 `batch_isend_irecv` 返回
  `_coalescing_manager` 收集的 `_end_coalescing()` 返回值；不能归因于
  Python 层错误地保存了单个 P2P 占位 Work。

上游 [PyTorch 2.13 ProcessGroupNCCL 源码](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)
中，非阻塞 `Work.wait()` 建立当前流对通信完成事件的依赖。日志说明当前运行栈的
恢复流事件未能充当可靠的主机完成边界，但尚不能确定厂商 C++ / HIP 层的具体缺陷。
本修改修复应用层的完成判定；64 卡超时是否彻底消失必须由目标环境复测确认。

## 唯一完成路径

预连接、同步分波、阶段结束均调用 `_wait_recovery_requests`：

1. 等待返回的 Work，让通信错误正常传播。
2. 对 `handle.device` 执行 `torch.cuda.synchronize(device)`，覆盖后端内部通信流。
   即使没有返回 Work，也不能跳过设备等待，因为可能存在 SELF 复制或已提交传输。
3. 阶段结束时，设备等待成功后才读取暂存接收数据并复制到目标分片。
4. 如有暂存复制，再同步复制所在的恢复流；随后清理请求和缓冲区，标记完成。

删除 `RecoveryTransferHandle.completion_event` 及全部生产调用点，不保留旧事件路径、
版本分支、重试或降级路径。保留原有按全局顺序分波的调度与训练重建顺序。

设备等待要求本 rank 在恢复期间没有尚待未来训练步骤完成的无关通信。
训练入口已在 DONOR 等待后允许健康副本继续训练，在 SELF/INTRA 等待后才重建受损副本。
这里不引入全局 barrier，健康副本完成自己的恢复通信后仍可继续计算。

## 本地验证

- 恢复语义套件：47 项通过，其中新增完成边界回归 17 项。
- 规划／迁移套件：141 项通过，隔离 GPU 包初始化，排除 `test_recovery_exec.py`。
- 传输分波套件：10 项通过，使用实际传输模块和独立加载的实际 rank 映射定义，
  跳过 HCU 导入引导。覆盖 64 卡故障 rank 13 与 16 卡故障 rank 5、大小分波、
  配对／字节数、全局依赖顺序、预连接及同步分波。
- 既有等待契约：4 项通过，独立加载原定义，覆盖重复等待、错误传播、分阶段等待和完成标记。
- Python 编译与 `git diff --check` 通过，新增文件已运行 `uv run isort`。

新增回归用延迟传输模拟 `Work.wait()` 与恢复流事件提前返回，实际执行规划、分片和复制代码。
最初的 12 项回归在修复前为 9 失败、3 通过，修复后全部通过；随后补充空 Work 列表和
仅 SELF 异步复制场景。CPU 模拟不能证明 HIP/RCCL 行为正确。

可直接运行的 CPU 套件：

```bash
python -X utf8 -m pytest -q tests/unit_tests/recovery_semantics
```

本地直接运行 `tests/unit_tests/recovery_decision` 曾因缺少 `triton` 在收集阶段失败，
因此上述隔离运行结果不代表完整 GPU 软件栈通过。Windows 初次运行另有默认 GBK 解码失败，
后续统一使用 `-X utf8`。

## 集群验收

进入原 DTK 容器并切换到仓库目录后，先运行新增的 8 组真实通信测试：

```bash
export LAUNCH_BACKEND=torchrun
export PYTHONPATH="$PWD/Megatron-LM:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -m torch.distributed.run --standalone --nproc-per-node 8 -m pytest -q \
  tests/unit_tests/nonuniform/test_nonuniform_parallel_distributed.py::test_real_nccl_nonuniform_parallel_recovery_p2p_places_target_shards
```

覆盖两个切分轴、普通／交错分片、同步／异步分波、四类模型和优化器状态；
等待返回后检查 Work 已完成，并逐元素比较目标张量。测试在 subset P2P 前先让恢复组成员
共同执行一次 collective，与生产路径预先收集元数据的条件一致。

随后沿用原 64 卡入口和 `fault_single_r13.yaml`，保持 `NU_RECOVERY_SYNC_WAVES=0`、
`NU_RECOVERY_WAVE_MB=256`，检查受损副本出现 `damaged_state_ready`、恢复步骤完成、
后续训练迭代继续，且无恢复组超时。如果仍卡在设备同步中，说明已阻止提前重建，但仍有
底层传输未完成；应保留各 rank 栈和最早超时 Work，继续定位，不能把等待位置改变视为修复成功。

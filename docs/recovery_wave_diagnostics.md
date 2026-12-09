# dc6d0f1 最小波次诊断补丁

本补丁用于区分跨波推进问题和某一波内未完成的传输，不宣称已经修复 RCCL 死锁。
保留预连接、波次边界、chunk 大小、op 顺序、配对方式和 `launch_async_segments` / `handle.wait()`。

## 唯一实验变量

仅 `NU_RECOVERY_SYNC_WAVES=1` 增加完整波次遍历、每波 Store 对齐和结构化日志。
`=0` 不访问诊断 Store，不输出这些日志，按原顺序提交非空批次。

训练入口克隆当前 rendezvous Store 的独立客户端，显式传入 `wave_sync_store` 和
`wave_sync_ranks`。不创建额外进程组，不对 recovery group 调用全局 barrier。

- DONOR：所有存活 rank 参与对齐。
- SELF/INTRA_REPLICA：所有需要重建的目标副本成员参与对齐，包括空波成员。
- 每波：提交非空批次，等待 Work 并同步设备，写入本 rank 完成键，等待参与集合的全部键。
- 空波不调用 `batch_isend_irecv([])`，仍执行设备同步和 Store 对齐。
- Store 键隔离 epoch、step、source classes、wave 和逻辑 rank；等待超时 600 秒。
- 异常输出 `WAVE_ERROR` 后原样抛出，停止后续波次，保留未释放缓冲区。
  `handle.wait()` 继续传播该错误，不会将失败的阶段标为可落地。

## 64 卡复测一次

使用原容器、节点分配、模型参数和 `fault_single_r13.yaml`，拉取本诊断提交后，
在**训练进程所在容器内**设置：

```bash
export LAUNCH_BACKEND=torchrun
export NU_RECOVERY_SYNC_WAVES=1
export NU_RECOVERY_WAVE_MB=256
git log -1 --oneline
python3 -c 'import torch, torch.distributed as d; print(torch.__version__, torch.version.hip, torch.version.git_version); assert callable(getattr(d.Store, "clone", None)), "diagnostic requires Store.clone"'
```

256 MiB 对应原默认设置；若之前复测显式使用其他值，本次保持此前值，以免改变波次切分。
若环境变量从外层 `docker run` 传入，需显式添加相应 `-e NAME=value`，只在宿主机 export
不保证进入容器。不要同时调整 RCCL 参数、超时、batch 内容或预连接。

沿用原 64 卡启动命令。为避免多个进程的长 JSON 行交错，建议给原 torchrun 增加
`--log-dir <本次新日志目录> --redirects 3`，保存各 rank 的 stdout/stderr；同时保留启动日志。
应收集全部 rank 的原始日志，以及首次真正的 Watchdog/Traceback 上下文，不只截取尾部。

预期 DONOR 对齐成员为 63 个；受损副本本地阶段成员为 15 个。
逻辑 rank 保留原编号：故障逻辑 rank 13 不参与，受损副本是 `0–12、14、15`；
对应 distributed rank 为 `0–14`。日志同时打印两种编号，不能再用 `logical_rank < 15` 过滤。

## 日志判读

所有事件均为单行 JSON，并立即 flush。共同字段为 epoch、step、phase、wave、
logical_rank、distributed_rank；阶段标题的 wave 为 null。

| 事件 | 含义 |
| --- | --- |
| WAVE_PHASE_START | 参与逻辑 rank 集合和全局总波数 |
| WAVE_START | 即将提交；包含本地全部 op，空波的 ops 为 [] |
| WAVE_SUBMITTED | batch 已返回，work_count 为返回 Work 数量；空波为 0 |
| WAVE_DONE | Work 等待与设备同步均已返回，尚未表示 staged receive 已写回 |
| WAVE_ALIGNED | 本波所有阶段成员都已经发布完成键 |
| WAVE_ERROR | submit / complete / align 阶段抛出异常，包含异常及参与集合 |

每个 op 包含 index、方向、逻辑/distributed peer、dtype、numel、nbytes、state_key、
source_rank、target_rank、reduced_axis_offset、reduced_axis_length 和 chunk_offset。
reduced_axis 字段使用迁移计划的 reduced-axis 坐标；chunk_offset 单位是展开 payload 的元素数。
日志只读取元数据，不读取 tensor 内容。

- START 后没有 SUBMITTED：该 rank 的 batch 调用尚未返回。
- SUBMITTED 后没有 DONE：Work/设备完成等待未返回；结合该波 op 配对和 Watchdog 定位。
  设备同步覆盖整个设备，不能仅据此断言 RCCL 单波内部存在缺陷。
- DONE 后没有 ALIGNED：等待同波其他参与者或 Store 操作；按参与集合找缺失的 DONE。
- 下一波可能先于其他 rank 的 ALIGNED **日志**出现，因为 Store 唤醒和 stdout 输出有先后；
  保证的是上一波全部完成键已存在，不保证跨进程日志的打印顺序。

若恢复完成并继续训练，结果强烈支持跨波/阶段推进不同步的解释，随后设计正式最小修复。
单次通过不能证明唯一根因。若仍卡住，应报告最早未完成的 phase/wave、各成员最后事件、
该波完整 op 列表，以及对应 PG GUID/SeqNum。旧进程组 abort 超时单独记录，不混作新恢复组超时。

## 本地验证范围

CPU 回归入口：

```bash
python -X utf8 -m pytest -q -o addopts='' tests/unit_tests/recovery_semantics
```

覆盖真实 FileStore 并发等待和超时、空波推进、阶段成员及编号、epoch/step/phase 隔离、
提交/完成/Store 异常、无返回 Work 时的设备等待、同步与异步批次一致性和训练入口注入。
现有真实 NCCL 分片测试也已传入正确的阶段成员和独立 Store；本地 CPU 测试不替代 DCU 复测。

本次本地执行结果：

- 恢复语义共 65 项通过。最后一次套件运行 64 项通过，一项误将 FileStore 的
  `RuntimeError("Wait timeout")` 预期为 `DistStoreError`；修正测试断言后单独复测通过。
  初次新增训练入口测试还缺少隔离加载所需的 torch 注入，修正后 8 组入口测试全部通过。
- 既有分波测试 10 项通过，使用实际生产定义、隔离 GPU 包引导运行。
- 直接加载 `dc6d0f1` 和补丁代码对照：64 卡故障布局的 412 个批次、16 卡故障布局的
  46 个批次在两版的同步/异步模式下完全一致，包含预连接、波次编号、op 顺序、peer、dtype、
  numel 和元素字节数。使用合成 schema 和 meta tensor，不是硬件吞吐测试。
- 真实 TCPStore 克隆连接运行生产同步波次逻辑通过；克隆连接等待时原 Store 仍可写入。
- `uv run isort --check-only`、7 个 Python 文件语法编译和 `git diff --check` 通过。
  uv 默认缓存最初因权限失败，改用仓库 `.pytest_cache/uv` 后通过；本机未安装 Black。
- 本机 PyTorch 为 CPU 构建，未运行 NCCL/RCCL 测试或 64 卡训练；这些结果不能证明硬件死锁已解除。

## 诊断代码精简复验

在 `6a78fc8` 上合并发送/接收的 P2POp 构造循环，直接生成完整 op 描述，删除中间计数、
二次元数据拼装以及空批次占位和过滤。生产代码净减少 24 行，接口和日志字段保持一致。

- 重构前后恢复语义套件均为 65 项通过，既有分波测试 10 项通过；额外加强的多 chunk 偏移断言通过。
- 与 `6a78fc8` 直接对照，同步和异步模式的批次、日志、Store 调用均逐项一致。
  64 卡合成场景为 412 个批次、2,802 条同步日志、1,362 次 Store 调用；
  16 卡小 chunk 场景为 107 个批次、1,010 条同步日志、494 次 Store 调用。
- 未更改波次切分、传输顺序、预连接、阶段成员及完成等待流程；硬件复测仍使用上述步骤。

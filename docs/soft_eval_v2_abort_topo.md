# 第 4 批建组探针与 RCCL 源码核对

## 约 500 ms 的 abort

T1 的 32/64 卡 `attempts/0/ranks/rank-0.log` 第 996–1000 行都给出 `RCCL 2.27.7-HEAD:3b793e3`、`/opt/dtk/lib/librccl.so.1` 和 ROCm 7.2.3。公开仓库按这个短提交号取源码返回 404。以下采用版本号同为 2.27.7 的公开 ROCm 7.2.0 源码核对。[上游版本](https://github.com/ROCm/rccl/blob/rocm-7.2.0/makefiles/version.mk)

- proxy service 有尚未处理完的异步请求时进行非阻塞查询，空闲时 poll 超时设为 500 ms。UDS service 线程也以 500 ms 为上限等待，返回后检查 stop 和 abort 标志。[普通代理](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/proxy.cc#L1659-L1664) · [UDS 代理](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/proxy.cc#L1841-L1854)
- 通信器释放时，最后一个共享代理引用进入等待线程退出的分支。等待时间取决于停止时所处的轮询位置、是否有事件提前唤醒及是否使用共享资源。一次超时上限不能当作每组必付的固定开销。[停止路径](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/proxy.cc#L1917-L1960) · [线程回收](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/init.cc#L397-L402)
- T1 的 host abort 区间与这个候选机制相容。归因需要 DTK 对应构建的源码或符号，以及在同一进程中把 proxy 线程的 poll 返回、线程退出和释放方等待区间与该组 abort 对齐。并发实验可测量重叠收益，无法独自定位原生等待点。

## 四种旧组释放时序

一键采集器对 `multi/check_nodes/probe_recovery_groups.py` 传入 `PROBE_ABORT_LAYOUT=1`。它根据 8b 初始布局构建并预热实际训练用的旧组，模拟 rank 13 退出，幸存者替换 WORLD，再对本机已脱离旧 WORLD 的子组逐一或并发执行 abort。按源拓扑枚举，32 卡的每卡旧组数为 8、9、10、12，分别有 12、12、4、4 张卡；64 卡各档卡数翻倍。每个 namespace 单独统计。WORLD 自身的回收发生在重建阶段。新组测试沿用一组成员未变、一组成员变化的数值与广播源检查，提交边界是探针内部的模拟提交。

| 模式 | 本卡旧通信器释放方式 | 时点 |
|---|---|---|
| control | 串行 | 新子组创建前 |
| parallel-abort | 一组一个线程 | 新子组创建前 |
| defer-abort | 串行 | 模拟提交后 |
| parallel-defer-abort | 一组一个线程 | 模拟提交后 |

每个任务独立输出 `worker.log` 和 `rank-N.json`。逐组 `abort_spans` 给出逻辑成员、namespace 及本进程单调时钟起止。用同卡并发区间重叠检验是否真正并行，每卡比较 `abort_s` 与含全员到齐等待的 `abort_with_peer_wait_s`，从 `result.json` 读取 `max_local_abort_s`、`slowest_rank`。同时核对模拟提交前的开销和提交后清理总耗时。原第 3 批的 reuse 和 both 仍用于单独验证相同成员组的句柄复用。

## 拓扑文件对照

`multi/check_nodes/probe_group_construction.py` 沿用 serial-all、parallel-all、serial-used、parallel-used。增加与 serial-all 使用同一目标布局和串行预热方式的 topo-reuse。两个拓扑步骤在同一分配的相同机器、相同设备顺序和网络配置下使用一份新的共享 `PROBE_TOPO_DIR`。

1. topo-dump 仅启动全卡 WORLD 的一次归约，所有本地 rank 参与拓扑融合。每机只让本机第一张卡以其全局 rank 写一次 `NCCL_TOPO_DUMP_FILE`。文件名为节点标识加 `.xml`。不同容器可传同一宿主的 `PROBE_NODE_NAME` 或 `SLURMD_NODENAME`，默认使用主机名。
2. topo-reuse 使用全新的进程，从本机对应 XML 设置 `NCCL_TOPO_FILE`，检查文件内容、SHA-256、每机八张卡及各使用通信组的 rank 的 RCCL 加载日志。若环境缺少这条加载证据，结果单列为未通过。上游源码加载后仍会补全、裁剪并融合拓扑，Topo 时间未必归零。[读取](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/graph/topo.cc#L1324-L1330) · [融合与写出](https://github.com/ROCm/rccl/blob/rocm-7.2.0/src/graph/topo.cc#L1375-L1421)
3. 每档核对 `rank-N.rccl.log`、`rank-N.json`、`result.json`。比较相同卡相同组宽的 `init_timings` 中 `topo_s` 和 `init_s` 分布，以及 `max_local_setup_s` 的变化。缺少原生计时则该项待测。并发模式下多组初始化可重叠，直接相加会高估墙钟。实际集群结果待回传。

所有实验均保持隔离，出现进程超时、释放异常、错误数值、错配的拓扑或缺少幸存者记录时，该次结果不得进入性能对比。

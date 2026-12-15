# 四仓共享故障流 v2

SOFT、ResiHP、Chameleon 和 ckpt 使用相同的 [v2 随机流](../experiments/e2e_eval/faults/v2/) 和 [SHA256SUMS](../experiments/e2e_eval/faults/v2/SHA256SUMS)。交接整个 v2 目录，保持 JSON 原字节。每个系统独立映射本系统的训练布局，因此同一事件可以命中不同物理卡。父目录中的 v1 物理序列仅供复核旧数据。

| 文件名（省略 .json） | 卡数 | 事件 | 整节点故障位置（从 1 计数） |
|---|---:|---|---|
| A-11-w64 / B-11-w64 | 64 | 8 单卡 / 4 单卡加 1 节点 | B 第 1 次 |
| A-11-w128 / B-11-w128 | 128 | 16 单卡 / 8 单卡加 1 节点 | B 第 2 次 |
| A-11 / A-22 / A-33 | 256 | 各 32 单卡 | 无 |
| B-11 | 256 | 16 单卡加 2 节点 | 第 3、17 次 |
| A-11-short | 256 | A-11 的前四次，供 T5 使用 | 无 |
| smoke | 16 | 种子 33，2 单卡 | 无 |

A、B 后的数字是种子，`-w64`、`-w128` 表示初始规模。物理 rank 固定为初始节点号乘 8 加本地卡号。故障后不修复，不重排物理编号。`fault_index` 从 1 起算。每个事件冻结 `kind`、选择用的 `u` 和步内比例 `offset`。两项浮点数范围均为 [0,1)，保留 JSON 读入的双精度值。SOFT 在计划注入时发送定时信号，受损训练进程在通信安全点退出。实际注入时刻随测量记录。

生成器使用 NumPy `Generator(PCG64(...))`。选择流种子为 `seed`，偏移流为 `[seed,1]`，每个事件各取一次 `random()`。节点时序流为 `[seed,2]`，执行 `choice(事件总数, size=节点事件数, replace=False)`，返回零基事件位置。四仓直接读取冻结值，禁止重抽或根据布局重新播种。

学习率、批量和初始布局统一执行[三规模训练合同](handoff_gbs1024.md)。

## 映射函数

`active_ranks` 是**故障时刻最近一次已提交布局中实际参与训练计算的物理 rank 集合**。排除闲置卡、已失效卡和只承担控制面的 rank。若 rank 0 仍参与训练，将其计入活动数，抽取单卡时再排除。节点 0 中的其他活动卡仍可单独抽取。节点故障排除整个节点 0，其余节点只需有一张活动卡即可入选，每个合格节点权重相等。

以下函数与 [SOFT 实现](../experiments/e2e_eval/faults/gen_sequences.py) 一致，直接复制即可。

```python
def map_fault(active_ranks, kind: str, u: float) -> list[int]:
    """Return the full physical target using the last committed training layout."""
    if not 0 <= u < 1:
        raise ValueError("invalid selection value")
    active = set(active_ranks)
    if kind == "single_gpu":
        candidates = sorted(active - {0})
    elif kind == "node_failure":
        candidates = sorted({r // 8 for r in active} - {0})
    else:
        raise ValueError("unknown fault kind")
    if not candidates:
        raise ValueError("no eligible fault target")
    selected = candidates[int(u * len(candidates))]
    if kind == "single_gpu":
        return [selected]
    return list(range(selected * 8, selected * 8 + 8))
```

没有合格目标时停止并报告，不跳过事件。各系统用同一随机流 SHA 和事件号对齐，按故障前的已提交布局复算目标。离线路径若发生分叉，每条路径按自身上一事件的结果映射。

## 三组测试向量

| active_ranks | kind | u | 返回物理目标 |
|---|---|---:|---|
| 0 至 63 | single_gpu | 0.12857020276919962 | [9] |
| [14,1,3,9]，rank 0 仅承担控制，其他卡闲置或已失效 | single_gpu | 0.5 | [9] |
| [0,7,9,13,16,23]，节点 2 曾损失 rank 19 | node_failure | 0.5 | [16,17,18,19,20,21,22,23] |

每次记录故障前的活动卡数 `active_count_before` 和完整物理目标 `target_ranks`。第三组中，节点 2 的全部 8 张卡下线，`previously_failed_ranks` 为 [19]，新增物理丢卡 `failed_ranks` 为 [16,17,18,20,21,22,23]。训练受损卡 `active_victims` 为 [16,23]，本次损失的闲置卡 `idle_victims` 为 [17,18,20,21,22]。仅向受损训练进程注入退出。累计丢卡 `cumulative_lost` 对历史物理目标取并集。若此前仅有 rank 19 失效，此时累计为 8，混合链丢卡数可能小于单卡数加节点数乘 8。

从 SOFT 根目录执行只读校验，无需 NumPy。

```bash
python3 -B experiments/e2e_eval/faults/gen_sequences.py --v2 --check experiments/e2e_eval/faults/v2
```

其他仓库可在接收的 v2 目录执行 `sha256sum -c SHA256SUMS`，并和 SOFT 提交中的清单独立核对。重建时使用生成器的 `--v2 --output` 和不存在的新目录。

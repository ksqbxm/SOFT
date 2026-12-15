# 四仓共享故障序列

正式运行使用 [v2 随机流](v2/) 和[四仓映射合同](../../../docs/handoff_faults_v2.md)。下文仅描述用于复核历史结果的旧版 v1。

## v1 历史物理故障序列

SOFT、ResiHP、Chameleon 和 ckpt 使用同一份 JSON 和 SHA256SUMS。运行时读取冻结文件，记录文件名和原始字节的 SHA-256。物理卡号始终按初始分配解释，故障后不修复、不回填、不压缩编号。

| 文件 | 事件数 | 最终丢卡数 | 用途 |
|---|---:|---:|---|
| A-11.json、A-22.json、A-33.json | 各 32 | 32 | 连续单卡故障 |
| B-11.json、B-22.json、B-33.json | 各 18 | 32 | 16 次单卡和 2 次整节点，节点事件一次性丢 8 卡 |
| A-11-short.json | 4 | 4 | A-11 的前 4 个事件，包含相同的步内偏移 |

## 校验和复现

从仓库根目录执行下列只读校验。Python 标准库即可完成校验。

```bash
python3 -B experiments/e2e_eval/faults/gen_sequences.py --check experiments/e2e_eval/faults
```

将整个目录交接给其他系统。若复制到数据目录，可把 `--check` 的参数改为副本目录，保留原仓库的校验脚本和 SHA256SUMS 作为校验依据。CPU 接口 `read_sequence(path)` 也核对文件名和冻结摘要。不同仓库若只接收文件，可以在接收目录执行 `sha256sum -c SHA256SUMS`，并同提供方独立核对清单。

生成器的 `--output` 接受一个尚不存在的新目录，需安装 NumPy。它生成全部文件和清单后与冻结版本核对。已有目录或字节不符时失败。跨系统比较统一使用本次冻结文件。

## 字段与采样

- 顶层 `schema_version=1`，`sequence_id` 对应文件名去掉扩展名，`seed` 为 11、22 或 33，`rng=PCG64`，`world_size=256`，`gpus_per_node=8`，`repair=false`。按 `events` 的顺序处理。
- `fault_index` 从 1 开始，`kind` 取 `single_gpu` 或 `node_failure`。同一事件中所有 `failed_ranks` 在同一时刻失效。其顺序与 `positions` 一一对应。每项的 `node_index`、`local_gpu` 均从 0 开始，标准全局 rank 等于 `8 * node_index + local_gpu`。
- `offset` 是在一次训练步内的目标注入比例，均匀分布于 `[0,1)`，单位为一整个步长。每个系统另记实际注入时刻和使用的参考步长。不得将比例直接当作秒数。
- `cumulative_lost` 是该事件结束时累计物理丢卡数，`lost_fraction` 为此数除以 256。命中某个系统的闲置卡仍计入累计丢卡，另记该系统的活动受损卡，不重抽、不复活。
- 三条随机流均采用 NumPy `Generator(PCG64(...))`。受损位置流用 `seed` 初始化，每次在升序存活卡或完整存活节点列表上均匀抽一个索引。偏移流用 `[seed, 1]` 初始化，每次取一个 `random()`。B 的节点时序流用 `[seed, 2]` 初始化，以 `choice(18, size=2, replace=False)` 选择两个零基事件下标。先前已缺卡的节点不能作为完整节点事件的目标。
- A-11 前四个 rank 为 34、32、204、128。规模扫描取首个物理位置 `(4, 2)`。B-11 的第 3 和第 17 次为整节点事件。

抽样包含控制节点。A-11、A-22、A-33、B-11 分别在第 8、9、30、8 次命中节点 0 的 rank 7、4、3、6。启动前独立检查运行时兼容性。若不支持该事件，保留原序列和失败原因，停止运行。

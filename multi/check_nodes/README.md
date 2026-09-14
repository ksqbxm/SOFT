## 节点筛查

```shell
1、到multi/check_nodes目录下，将要筛查的节点写入clushnode文件
2、bash clush.sh，检查环境基本情况，如显存、内存等是否已释放
3、打开check_nodes.sh，将基本环境变量补齐或做相应修改
4、bash run_check.sh num_node # num_node可从[1, 4, 8, 512, 1024]任选一
```
## 异构并行执行器移植探针（P0）

执行器销毁重建路径的四个门禁探针（均需 torchrun，目标节点全绿为准入）：

```shell
cd multi/check_nodes
torchrun --nproc_per_node=8 probe_rccl_reinit.py      # 销毁重建 default PG 计时+正确性
torchrun --nproc_per_node=8 probe_torchrun_exit.py    # 部分 rank os._exit(0) 后幸存者继续
torchrun --nproc_per_node=8 probe_pg_cost.py          # RCCL 建组单价（成员侧计时,2/4/8 成员×3轮+gloo对照）
torchrun --nproc_per_node=8 probe_split_group.py      # dist.split_group 批量路径（4 pair + 全单例轮）
```

## <div align="center"><strong>hcu-megatron</strong></div>
### 简介
本项目通过替换megatron的函数或类，引入新的特性或者实现更好的性能。

## 安装

> 版本依赖：dtk >= 25.04，transformer-engine >= 2.4.0，torch >= 2.6.0

### 方式一：pip 安装 whl 包

直接下载已编译好的 whl 包安装：

```bash
pip install hcu_megatron*.whl
```

### 方式二：源码下载与编译

**1. 下载源码(git或者离线)**

git 方式：

```bash
git clone -b core_v0.17.0 --recurse-submodules http://42.228.13.241:10068/hcutoolkit/deeplearing/hcu_megatron.git
```

离线方式：

1. 下载仓库离线代码包
2. 点击 `Megatron-LM@版本号`，下载对应版本的 Megatron-LM 离线代码包
3. 将 Megatron-LM 离线代码包解压到 `hcu_megatron/Megatron-LM` 目录下

**2. 编译并安装**

```bash
cd hcu_megatron
python3 setup.py -v bdist_wheel
pip install dist/hcu_megatron*.whl
```

## 使用方式

### 集成到 Megatron-LM

在 Megatron-LM 目录下的 `pretrain_gpt.py` 中新增一行导入：

```python
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)

from hcu_megatron import megatron_adaptor     # 新增此行
```

使用时需确保 hcu-megatron 版本与 Megatron-LM 版本对应。

### 运行训练

进入 `examples` 目录，选择对应模型的执行脚本：

```
examples/
├── deepseek_v3
├── gpt3
├── llama
├── mixtral
└── qwen
```

以 DeepSeek V3 671B 为例：

```bash
cd examples/deepseek_v3
# num_nodes 为运行的节点数 默认8卡/机
bash run_deepseekv3_671B.sh hostfile_deepseekv3_671B num_nodes
```

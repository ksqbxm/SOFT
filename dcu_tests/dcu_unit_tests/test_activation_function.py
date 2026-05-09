import pytest
import torch
import sys

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils
from dcu_megatron.training.arguments import parse_args
from megatron.training.global_vars import set_global_variables
from dcu_megatron import megatron_adaptor


class TestActivationFunction:
    
    @classmethod
    def setup_class(cls):
        """整个测试类只初始化一次"""
        # 保存原始argv
        original_argv = sys.argv.copy()
        sys.argv = ['pytest']
        
        try:
            args = parse_args()
            args.data_parallel_size = 1
            args.micro_batch_size = 1
            args.global_batch_size = 16
            args.recompute_activation_function = True
            args.recompute_activation_function_num_layers = 2
            set_global_variables(args, build_tokenizer=False)
            Utils.initialize_model_parallel(1, 1)
            model_parallel_cuda_manual_seed(123)
            
            # 配置和模型可以复用
            cls.transformer_config = TransformerConfig(
                num_layers=2, 
                hidden_size=12, 
                num_attention_heads=4, 
                use_cpu_initialization=True,
            )
            cls.mlp = MLP(cls.transformer_config, get_gpt_layer_local_spec().submodules.mlp.submodules)
        finally:
            sys.argv = original_argv
    
    @classmethod
    def teardown_class(cls):
        """整个类测试结束后清理一次"""
        Utils.destroy_model_parallel()
        
        # 清理全局变量
        from megatron.training import global_vars
        if hasattr(global_vars, '_GLOBAL_ARGS'):
            global_vars._GLOBAL_ARGS = None
    
    def test_constructor(self):
        assert isinstance(self.mlp, MLP)
        num_weights = sum([p.numel() for p in self.mlp.parameters()])
        assert num_weights == 1212
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_forward(self):
        mlp = self.mlp
        mlp.cuda()
        hidden_states = torch.ones((32, 2, mlp.config.hidden_size))
        hidden_states = hidden_states.cuda()
        output, output_bias = mlp(hidden_states)
        assert output.shape[0] == 32
        assert output.shape[1] == 2
        assert output.shape[2] == mlp.config.hidden_size
        assert output_bias.shape[0] == mlp.config.hidden_size
        assert output.dtype == torch.float32
        assert output.device.type == 'cuda'
        assert output_bias.device.type == 'cuda'
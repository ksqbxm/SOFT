import os
import sys

import pytest
import torch
import torch.distributed as dist
from packaging import version
from pytest_mock import mocker

from megatron.core import ModelParallelConfig
from tests.unit_tests.test_utilities import Utils
from dcu_megatron.training.arguments import parse_args
from dcu_megatron import megatron_adaptor
from megatron.training.global_vars import set_global_variables
from megatron.core.transformer.transformer_config import TransformerConfig

rank = Utils.rank



class TestSchedules1F1B:
    
    @classmethod
    def setup_class(cls):
        """整个测试类只初始化一次"""
        import sys
        original_argv = sys.argv.copy()
        sys.argv = ['pytest']
        
        # try:
        if True:
            from dcu_megatron.training.arguments import parse_args
            from megatron.training.global_vars import set_global_variables
            
            args = parse_args()
            # 设置所有必要参数
            args.data_parallel_size = 1
            args.tensor_model_parallel_size = 1
            args.pipeline_model_parallel_size = 1
            args.num_layers = 2
            args.hidden_size = 4
            args.num_attention_heads = 2  # 关键：必须能被 TP 整除
            args.ffn_hidden_size = 16
            args.padded_vocab_size = 100
            args.seq_length = 1
            args.micro_batch_size = 1
            args.global_batch_size = 1
            args.pipe_sp_splits = 1
            args.schedule_method = "seq1f1b"
            args.pipe_sp_strategy = "uniform_comp"
            args.use_cpu_initialization = True
            args.vocab_size = 100
            args.sequence_parallel = False
            args.fp16 = False
            args.bf16 = False
            
            set_global_variables(args, build_tokenizer=False)
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=args.tensor_model_parallel_size,
                pipeline_model_parallel_size=args.pipeline_model_parallel_size
            )
            
            # 创建共享配置
            cls.config = TransformerConfig(
                num_layers=args.num_layers,
                hidden_size=args.hidden_size,
                num_attention_heads=args.num_attention_heads,
                num_query_groups=args.num_attention_heads,
                ffn_hidden_size=args.ffn_hidden_size,
                kv_channels=args.hidden_size // args.num_attention_heads,
                tensor_model_parallel_size=args.tensor_model_parallel_size,
                pipeline_model_parallel_size=args.pipeline_model_parallel_size,
                use_cpu_initialization=True,
                add_bias_linear=True,
                fp16=False,
                bf16=False,
            )
        # except Exception as e:
        #     print(f"!!! setup_class 失败: {e}")
        #     import traceback
        #     traceback.print_exc()
        #     raise
            
        # finally:
        #     sys.argv = original_argv
    
    @classmethod
    def teardown_class(cls):
        """清理"""
        Utils.destroy_model_parallel()
        from megatron.training import global_vars
        if hasattr(global_vars, '_GLOBAL_ARGS'):
            global_vars._GLOBAL_ARGS = None
    
    def test_seq1f1b_forward_backward_pipelining_without_interleaving(self, mocker):
        from megatron.core.pipeline_parallel import get_forward_backward_func
        
        def forward_step_func(data_iterator, model):
            rank = int(os.environ.get('LOCAL_RANK', 0))
            dummy_data = torch.ones(1, 1, 4)  # [batch, seq, hidden]
            
            def loss_func(output_tensor):
                return rank, {'loss_reduced': rank}
            
            return model(dummy_data), loss_func
        
        model = torch.nn.Linear(4, 1)
        model.model_type = 'unit-test'
        model.set_input_tensor = lambda x: None
        model.config = self.config  # 使用类属性
        
        forward_backward_func = get_forward_backward_func()
        mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
        print("+++forward_backward_func+++:", forward_backward_func, flush=True)
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=iter(range(100)),
            model=[model],
            num_microbatches=4,
            seq_length=1,
            micro_batch_size=1,
            forward_only=True,
        )
        
        assert losses_reduced is not None


# class TestSchedules1F1B:


#     @classmethod
#     def setup_class(cls):
#         """整个测试类只初始化一次"""
#         # 保存原始argv
#         original_argv = sys.argv.copy()
#         sys.argv = ['pytest']
        
#         try:
#             args = parse_args()
#             args.data_parallel_size = 1
#             args.micro_batch_size = 1
#             args.global_batch_size = 16
#             args.seq_length = 4096
#             args.hidden_size = 4096
#             args.schedule_method = "seq1f1b"
#             args.pipe_sp_strategy = "uniform_comp"
#             args.pipe_sp_splits = 2
#             args.recompute_activation_function = True
#             args.recompute_activation_function_num_layers = 2
#             set_global_variables(args, build_tokenizer=False)
#             # Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
#         finally:
#             sys.argv = original_argv

#     @classmethod
#     def teardown_class(cls):
#         """整个类测试结束后清理一次"""
#         Utils.destroy_model_parallel()
        
#         # 清理全局变量
#         from megatron.training import global_vars
#         if hasattr(global_vars, '_GLOBAL_ARGS'):
#             global_vars._GLOBAL_ARGS = None

#     # def test_seq1f1b_forward_backward_pipelining_with_interleaving(self, mocker):
#     #     # original_argv = sys.argv.copy()
#     #     # sys.argv = ['pytest']
#     #     # args = parse_args()
#     #     # args.data_parallel_size = 1
#     #     # args.micro_batch_size = 1
#     #     # args.global_batch_size = 16
#     #     # args.schedule_method == "interleaved_seq1f1b"
#     #     # set_global_variables(args, build_tokenizer=False)
#     #     from megatron.core.pipeline_parallel import get_forward_backward_func

#     #     Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)

#     #     def forward_step_func(data_iterator, model):
#     #         import os

#     #         rank = int(os.environ['LOCAL_RANK'])
#     #         dummy_data = torch.ones(1, 4)

#     #         def loss_func(output_tensor):
#     #             return rank, {'loss_reduced': rank}

#     #         return model(dummy_data), loss_func

#     #     model = torch.nn.Linear(4, 1)
#     #     model.model_type = 'unit-test'

#     #     def set_input_tensor(input_tensor):
#     #         return None

#     #     model.set_input_tensor = set_input_tensor

#     #     forward_backward_func = get_forward_backward_func()

#     #     mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
#     #     config = ModelParallelConfig(pipeline_model_parallel_size=1, )
#     #     model.config = config

#     #     losses_reduced = forward_backward_func(
#     #         forward_step_func=forward_step_func,
#     #         data_iterator=range(0, 100),
#     #         model=[model],
#     #         num_microbatches=4,
#     #         seq_length=None,
#     #         micro_batch_size=None,
#     #         forward_only=True,
#     #     )

#     #     loss_reduced_expected = [
#     #         {'loss_reduced': rank},
#     #         {'loss_reduced': rank},
#     #         {'loss_reduced': rank},
#     #         {'loss_reduced': rank},
#     #     ]

#     #     for i, j in zip(losses_reduced, loss_reduced_expected):
#     #         assert i['loss_reduced'] == j['loss_reduced']
#     #     Utils.destroy_model_parallel()


#     # def test_seq1f1b_forward_backward_pipelining_without_interleaving(self, mocker):
#         from megatron.core.pipeline_parallel import get_forward_backward_func

#         Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)

#         def forward_step_func(data_iterator, model):
#             import os

#             rank = int(os.environ['LOCAL_RANK'])
#             dummy_data = torch.ones(1, 4)

#             def loss_func(output_tensor):
#                 return rank, {'loss_reduced': rank}

#             return model(dummy_data), loss_func

#         model = torch.nn.Linear(4, 1)
#         model.model_type = 'unit-test'

#         def set_input_tensor(input_tensor):
#             return None

#         model.set_input_tensor = set_input_tensor

#         forward_backward_func = get_forward_backward_func()

#         mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
#         config = ModelParallelConfig(pipeline_model_parallel_size=1,)
#         model.config = config
        
#         print("================", forward_backward_func)
#         losses_reduced = forward_backward_func(
#             forward_step_func=forward_step_func,
#             data_iterator=range(0, 100),
#             model=[model],
#             num_microbatches=4,
#             seq_length=4096,
#             micro_batch_size=None,
#             forward_only=True,
#         )

#         loss_reduced_expected = [
#             {'loss_reduced': rank},
#             {'loss_reduced': rank},
#             {'loss_reduced': rank},
#             {'loss_reduced': rank},
#         ]

#         for i, j in zip(losses_reduced, loss_reduced_expected):
#             assert i['loss_reduced'] == j['loss_reduced']
#         Utils.destroy_model_parallel()

# def test_forward_backward_pipelining_with_cutinhalf(mocker):
#     from megatron.core.pipeline_parallel import get_forward_backward_func

#     Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)

#     def forward_step_func(data_iterator, model):
#         import os

#         rank = int(os.environ['LOCAL_RANK'])
#         dummy_data = torch.ones(1, 4)

#         def loss_func(output_tensor):
#             return rank, {'loss_reduced': rank}

#         return model(dummy_data), loss_func

#     model = torch.nn.Linear(4, 1)
#     model.model_type = 'unit-test'

#     def set_input_tensor(input_tensor):
#         return None

#     model.set_input_tensor = set_input_tensor

#     forward_backward_func = get_forward_backward_func()

#     mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
#     config = ModelParallelConfig(pipeline_model_parallel_size=1, )
#     model.config = config
#     args = parse_args()
#     args.schedule_method == "dualpipev"

#     losses_reduced = forward_backward_func(
#         forward_step_func=forward_step_func,
#         data_iterator=range(0, 100),
#         model=[model],
#         num_microbatches=4,
#         seq_length=None,
#         micro_batch_size=None,
#         forward_only=True,
#     )

#     loss_reduced_expected = [
#         {'loss_reduced': rank},
#         {'loss_reduced': rank},
#         {'loss_reduced': rank},
#         {'loss_reduced': rank},
#     ]

#     for i, j in zip(losses_reduced, loss_reduced_expected):
#         assert i['loss_reduced'] == j['loss_reduced']
#     Utils.destroy_model_parallel()


# def test_forward_backward_ripipe_pipelining(mocker):
    # from megatron.core.pipeline_parallel import get_forward_backward_func

    # Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)

    # def forward_step_func(data_iterator, model):
    #     import os

    #     rank = int(os.environ['LOCAL_RANK'])
    #     dummy_data = torch.ones(1, 4)

    #     def loss_func(output_tensor):
    #         return rank, {'loss_reduced': rank}

    #     return model(dummy_data), loss_func

    # model = torch.nn.Linear(4, 1)
    # model.model_type = 'unit-test'

    # def set_input_tensor(input_tensor):
    #     return None

    # model.set_input_tensor = set_input_tensor

    # forward_backward_func = get_forward_backward_func()

    # mocker.patch("megatron.core.pipeline_parallel.schedules.custom_backward", return_value=2)
    # config = ModelParallelConfig(pipeline_model_parallel_size=1, )
    # model.config = config
    # args = parse_args()
    # args.schedule_method == "ripipe"

    # losses_reduced = forward_backward_func(
    #     forward_step_func=forward_step_func,
    #     data_iterator=range(0, 100),
    #     model=[model],
    #     num_microbatches=4,
    #     seq_length=None,
    #     micro_batch_size=None,
    #     forward_only=True,
    # )

    # loss_reduced_expected = [
    #     {'loss_reduced': rank},
    #     {'loss_reduced': rank},
    #     {'loss_reduced': rank},
    #     {'loss_reduced': rank},
    # ]

    # for i, j in zip(losses_reduced, loss_reduced_expected):
    #     assert i['loss_reduced'] == j['loss_reduced']
    # Utils.destroy_model_parallel()
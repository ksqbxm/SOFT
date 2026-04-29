# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.

"""Pretrain GPT with SP and Vocab Parallel support."""

# Capture the true program start time BEFORE any heavy imports.
import time
_PROGRAM_START_TIME = time.time()

import json
import os
import warnings

# Suppress warnings on all ranks but rank 0.
rank = int(os.environ.get('RANK', 0))
if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.distributed
import copy
from typing import List, Optional, Tuple, Union
from functools import partial

from megatron.core import parallel_state
from megatron.core import tensor_parallel
from megatron.training import get_args, print_rank_0, get_timers, get_tokenizer
from megatron.training import inprocess_restart, set_startup_timestamps
from dcu_megatron.core.pipeline_parallel.seq1f1b.sp_utils import get_splits
from megatron.core.enums import ModelType
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.models.gpt import GPTModel
from megatron.training import pretrain
from megatron.core.utils import get_attr_wrapped_model, StragglerDetector, get_thd_batch_on_this_cp_rank, get_batch_on_this_hybrid_cp_rank

from megatron.training.utils import average_losses_across_data_parallel_group
from megatron.training.arguments import core_transformer_config_from_args
from megatron.core.transformer.spec_utils import import_module
from megatron.core.models.gpt.heterogeneous.heterogeneous_layer_specs import (
    get_gpt_heterogeneous_layer_spec,
)
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.training.utils import (
    unwrap_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_blend_and_blend_per_split,
    is_first_or_last_pipeline_stage,
)
from model_provider import model_provider
from gpt_builders import gpt_builder
from megatron.core.tokenizers.text.utils.build_tokenizer import build_tokenizer

from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank, get_mtp_ranks
from megatron.training.datasets.fim_dataset import GPTFIMDataset, GPTFIMDatasetConfig
import megatron.legacy.model  # isort: skip
from megatron.training.datasets.sft_dataset import SFTDataset

# NOTE: Loading `megatron.legacy.model` earlier fails due to circular import
try:
    from megatron.post_training.arguments import add_modelopt_args, modelopt_args_enabled
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt
    from megatron.post_training.model_provider import model_provider as model_provider_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

# DCU Megatron imports
from dcu_megatron.core.parallel_state import get_virtual_vocab_parallel_chunk
from input_store import InputStore
from dcu_megatron import megatron_adaptor

stimer = StragglerDetector()


def get_batch(data_iterator, vp_stage: Optional[int] = None, microbatch_id=None):
    """Generate a batch with support for vocab parallel, MTP, and packed sequences."""
    args = get_args()
    config = core_transformer_config_from_args(args)
    
    # TODO: this is pretty hacky, find a better way
    if not args.enable_vocab_parallel and not is_first_or_last_pipeline_stage(vp_stage) and (
        (not mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage))):
        return None, None, None, None, None, None

    if (
        get_args().schedule_method == "dualpipev"
        and parallel_state.is_pipeline_last_stage(ignore_virtual=True)
    ):
        return None, None, None, None, None, None

    # get batches based on the TP rank you are on
    batch = get_batch_on_this_tp_rank(
        data_iterator,
        mtp_on_this_rank=mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    )

    cu_seqlens = batch.pop('cu_seqlens', None)
    cu_seqlens_padded = batch.pop('cu_seqlens_padded', None)
    max_seqlen = batch.pop('max_seqlen', None)
    local_cp_size = batch.pop('local_cp_size', None)
    if local_cp_size is not None:
        local_cp_size = int(local_cp_size.item())

    if cu_seqlens is None and local_cp_size is None:
        # slice batch along sequence dimension for context parallelism
        batch = get_batch_on_this_cp_rank(batch)
        packed_seq_params = None
    elif local_cp_size is None:  # Packed THD format
        assert max_seqlen.dim() == 1
        batch, packed_seq_params = get_thd_batch_on_this_cp_rank(batch, cu_seqlens, cu_seqlens_padded, max_seqlen)
    else:  # Hybrid CP format
        batch, packed_seq_params = get_batch_on_this_hybrid_cp_rank(batch, local_cp_size)

    if (get_args().enable_vocab_parallel) and (get_virtual_vocab_parallel_chunk() == 2):
        InputStore.save_batch(microbatch_id, (*batch.values(), packed_seq_params))

    return (*batch.values(), packed_seq_params)


def get_batch_sp(data_iterator, vp_stage: Optional[int] = None, microbatch_id=None):
    """Get batch with sequence parallel support (SP version)."""
    offset = -1
    global_data = None
    count = 0

    def get_data(*args, **kwargs):
        pipe_sp = get_args().pipe_sp_splits
        nonlocal global_data, offset
        nonlocal count
        if offset == -1 or offset + 1 == pipe_sp:
            global_data = get_batch(data_iterator, vp_stage, microbatch_id)
            count += 1

        offset = (offset + 1) % pipe_sp
        tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = global_data
        if tokens is not None:
            seq_length = tokens.size(1)
            global_args = get_args()
            global_args.pipe_sp_strategy = "average" if global_args.pipe_sp_splits == 1 else global_args.pipe_sp_strategy
            if global_args.pipe_sp_strategy == "uniform_comp":
                l_s = 0
                for idx, split in enumerate(get_splits()):
                    _tokens = tokens[:, l_s:l_s + split]
                    _labels = labels[:, l_s:l_s + split]
                    _loss_mask = loss_mask
                    _loss_mask._start = l_s
                    _loss_mask._end = l_s + split
                    _position_ids = position_ids[:, l_s:l_s + split]
                    local_data = (_tokens, _labels, _loss_mask, attention_mask, _position_ids, offset, packed_seq_params)
                    l_s += split
                    if idx == offset:
                        break

            elif global_args.pipe_sp_strategy == "average":
                tokens = tokens.chunk(pipe_sp, dim=1)[offset]
                labels = labels.chunk(pipe_sp, dim=1)[offset]
                loss_mask._start = seq_length // pipe_sp * offset
                loss_mask._end = seq_length // pipe_sp * (offset + 1)
                position_ids = position_ids.chunk(pipe_sp, dim=1)[offset]
                local_data = (tokens, labels, loss_mask, attention_mask, position_ids, offset, packed_seq_params)

            return local_data
        else:
            return tokens, labels, loss_mask, attention_mask, position_ids, offset, packed_seq_params
    return get_data

# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func_sp(loss_mask, output_tensor):
    """Loss function with sequence parallel support (SP version)."""
    losses = output_tensor.float()
    start = loss_mask._start
    end = loss_mask._end
    loss_mask_p = loss_mask[:, start:end]
    loss_mask = loss_mask.contiguous()
    loss_mask = loss_mask.view(-1).float()
    args = get_args()
    if get_args().pipe_sp_splits > 1:
        loss_mask_p = loss_mask_p.contiguous().view(-1).float()
        loss = torch.sum(losses.view(-1) * loss_mask_p) / loss_mask.sum() * args.pipe_sp_splits
    else:
        loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
    
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,
            fatal=False,
        )

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss, {'lm loss': averaged_loss[0]}


def loss_func(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor, model: Optional[GPTModel] = None
):
    """Loss function with support for ModelOpt and standard loss."""
    args = get_args()

    if has_nvidia_modelopt and getattr(args, 'modelopt_enabled', False):
        loss, num_tokens, report = loss_func_modelopt(loss_mask, output_tensor, model=model)
    else:
        losses = output_tensor.view(-1).float()
        loss_mask = loss_mask.view(-1).float()
        loss = torch.sum(losses * loss_mask)

        num_tokens = loss_mask.sum().clone().detach().to(torch.int)
        report = {'lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
    
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,
            fatal=False,
        )

    return loss, num_tokens, report


def forward_step(data_iterator, model: GPTModel, return_schedule_plan: bool = False, microbatch_id=None):
    """Forward training step with SP and non-SP support."""
    args = get_args()
    timers = get_timers()

    # Use SP version if pipe_sp_splits > 1
    if args.pipe_sp_splits > 1:
        return forward_step_sp(data_iterator, model, return_schedule_plan, microbatch_id)

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = get_batch(
            data_iterator, vp_stage, microbatch_id=microbatch_id
        )
    timers('batch-generator').stop()

    with stimer:
        if args.use_legacy_models:
            output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
        else:
            if return_schedule_plan:
                assert args.overlap_moe_expert_parallel_comm, \
                    "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
                schedule_plan = model.build_schedule_plan(
                    tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask
                )
                return schedule_plan, partial(loss_func, loss_mask, model=model)
            else:
                output_tensor = model(
                    tokens, position_ids, attention_mask, labels=labels,
                    loss_mask=loss_mask, packed_seq_params=packed_seq_params
                )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def forward_step_sp(data_iterator, model: GPTModel, return_schedule_plan: bool = False, microbatch_id=None):
    """Forward step with sequence parallel support."""
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    vp_stage = get_attr_wrapped_model(model, "vp_stage")
    get_batch_sp_func = get_batch_sp(data_iterator, vp_stage, microbatch_id)
    tokens, labels, loss_mask, attention_mask, position_ids, offset, packed_seq_params = get_batch_sp_func(
        data_iterator, vp_stage)
    timers('batch-generator').stop()

    global stimer
    with stimer:
        if args.use_legacy_models:
            output_tensor = model(tokens, position_ids, attention_mask,
                          labels=labels, micro_sp_idx=offset)
        else:
            if return_schedule_plan:
                assert args.overlap_moe_expert_parallel_comm, \
                    "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
                schedule_plan = model.build_schedule_plan(
                    tokens, position_ids, attention_mask, labels=labels,
                    loss_mask=loss_mask, micro_sp_idx=offset
                )
                return schedule_plan, partial(loss_func_sp, loss_mask)
            else:
                output_tensor = model(
                    tokens, position_ids, attention_mask, labels=labels,
                    loss_mask=loss_mask, micro_sp_idx=offset, packed_seq_params=packed_seq_params
                )

    return output_tensor, partial(loss_func_sp, loss_mask)


def is_dataset_built_on_rank(vp_stage=None):
    """Check if dataset should be built on current rank."""
    args = get_args()
    if args.enable_vocab_parallel:
        return parallel_state.get_tensor_model_parallel_rank() == 0

    config = core_transformer_config_from_args(args)
    return (
        is_first_or_last_pipeline_stage(vp_stage)
        or mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    ) and parallel_state.get_tensor_model_parallel_rank() == 0


def core_gpt_dataset_config_from_args(args):
    """Create GPT dataset config from args with support for FIM and other features."""
    if args.legacy_tokenizer:
        tokenizer = get_tokenizer()
    else:
        tokenizer = build_tokenizer(args)

    # Sometimes --data-path is too long, instead we parse it from a file.
    blend: Optional[Tuple[List[str], Optional[List[float]]]]
    blend_per_split: Optional[List[Optional[Tuple[List[str], Optional[List[float]]]]]]
    blend, blend_per_split = get_blend_and_blend_per_split(args)

    sequences_per_dataset = None
    if args.per_dataset_sequences_path is not None:
        with open(args.per_dataset_sequences_path, "r") as f:
            sequences_per_dataset = json.load(f)

    data_args = {
        "random_seed": args.seed,
        "sequence_length": args.seq_length,
        "blend": blend,
        "blend_per_split": blend_per_split,
        "split": args.split,
        "multiple_validation_sets": args.multiple_validation_sets,
        "full_validation": args.full_validation,
        "num_dataset_builder_threads": args.num_dataset_builder_threads,
        "path_to_cache": args.data_cache_path,
        "mmap_bin_files": args.mmap_bin_files,
        "tokenizer": tokenizer,
        "reset_position_ids": args.reset_position_ids,
        "reset_attention_mask": args.reset_attention_mask,
        "eod_mask_loss": args.eod_mask_loss,
        "create_attention_mask": args.create_attention_mask_in_dataloader,
        "object_storage_cache_path": args.object_storage_cache_path,
        "mid_level_dataset_surplus": args.mid_level_dataset_surplus,
        "allow_ambiguous_pad_tokens": args.allow_ambiguous_pad_tokens,
        "fast_cache_load": args.dataloader_fast_cache_load,
        "sequences_per_dataset": sequences_per_dataset,
        "defer_npy_index_mmap": args.dataloader_defer_npy_index_mmap,
        "context_parallel_size": args.context_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "sequence_parallel_size": args.tensor_model_parallel_size * args.sequence_parallel,
        "hybrid_context_parallel": args.hybrid_context_parallel,
    }

    # add FIM args to the config
    if args.fim_data:
        extra_tokens = {
            "prefix": args.fim_prefix_token,
            "middle": args.fim_middle_token,
            "suffix": args.fim_suffix_token,
            "pad": args.fim_pad_token,
            "eod": args.fim_eod_token,
        }
        data_args.update({
            "fim_rate": args.fim_rate,
            "fim_spm_rate": args.fim_spm_rate,
            "fim_extra_tokens": extra_tokens,
            "fim_split_sample": args.fim_split_sample,
            "fim_fragment_rate": args.fim_fragment_rate,
            "fim_no_prefix": args.fim_no_prefix,
        })
        return GPTFIMDatasetConfig(**data_args)

    return GPTDatasetConfig(**data_args)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets."""
    args = get_args()

    config = core_gpt_dataset_config_from_args(args)

    if args.sft:
        dataset_type = SFTDataset
    else:
        if args.mock_data:
            dataset_type = MockGPTDataset
        elif args.fim_data:
            dataset_type = GPTFIMDataset
        else:
            dataset_type = GPTDataset

    print_rank_0("> building train, validation, and test datasets for GPT ...")
    is_dataset_built = partial(is_dataset_built_on_rank, vp_stage=vp_stage)
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type, train_val_test_num_samples,
        partial(is_dataset_built_on_rank, vp_stage=vp_stage), config
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


def get_embedding_ranks(pp_ranks: List[int]):
    """Get the embedding ranks."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        config = core_transformer_config_from_args(args)
        mtp_ranks = get_mtp_ranks(pp_ranks, config)
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        store=store,
        get_embedding_ranks=get_embedding_ranks,
    )
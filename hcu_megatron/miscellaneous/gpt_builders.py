from functools import wraps

from hcu_megatron.training.utils import print_rank_message
from hcu_megatron.core.parallel_state import get_parallel_group_ranks


def gpt_builder_wrapper(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        model = fn(*args, **kwargs)
        # The nonuniform parallel executor path never runs vanilla
        # initialize_model_parallel, so PARALLEL_GROUP_RANKS_MAP stays empty;
        # fall back to rank 0 as the print rank instead of indexing [].
        pp_group_ranks = get_parallel_group_ranks().get("PIPELINE_MODEL_PARALLEL_GROUP") or []
        print_rank_message(model, rank_id=pp_group_ranks[0] if pp_group_ranks else 0)

        return model

    return wrapper

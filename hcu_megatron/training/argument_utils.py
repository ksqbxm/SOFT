from functools import wraps

_CONFIG = None
_CONFIG_ARGS = None
_CONFIG_LAYOUT = None
_CONFIG_CLASS = None


def core_transformer_config_from_args_wrapper(func):
    @wraps(func)
    def wrapper(args, config_class=None):
        global _CONFIG, _CONFIG_ARGS, _CONFIG_LAYOUT, _CONFIG_CLASS
        # Layouts are immutable. A new recovery topology needs a fresh config,
        # including constructor-derived fields, without mutating the donor model.
        layout = getattr(args, "nonuniform_parallel_layout", None)
        if (
            _CONFIG is not None
            and _CONFIG_ARGS is args
            and _CONFIG_LAYOUT is layout
            and _CONFIG_CLASS is config_class
        ):
            return _CONFIG

        config = func(args, config_class=config_class)
        _CONFIG = config
        _CONFIG_ARGS = args
        _CONFIG_LAYOUT = layout
        _CONFIG_CLASS = config_class
        return config

    return wrapper

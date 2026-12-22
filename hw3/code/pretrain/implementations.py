"""Student functions from the Part Two notebook."""

from dataclasses import dataclass, fields
from typing import Callable


def missing_recurrent_attention(*args, **kwargs):
    """Guard the recurrent path before the notebook's recurrent task is filled."""
    raise RuntimeError("Complete the recurrent linear attention cell first.")


@dataclass(frozen=True)
class PretrainImplementations:
    """Collect the current student functions for checks and model construction.
    
    Parameters
    ----------
    causal_attention : callable
        Function (q, k, v) returning causal attention output.
    recurrent_linear_attention : callable
        Function (q, k, v, state=None, eps=1e-6) returning output and final state.
        Use missing_recurrent_attention for a Transformer-only run.
    rope_forward : callable
        Function (module, x, position_offset=0) applying RoPE.
    mha_forward : callable
        Function (module, x, position_offset=0, linear_backend="parallel")
        applying multi-head attention.
    swiglu_forward : callable
        Function (module, x) applying the feed-forward transformation.
    cross_entropy : callable
        Function (logits, targets) returning scalar mean loss.
    
    Notes
    -----
    The collection is immutable. Recreate it with make_implementations()
    after rerunning an edited function cell.
    """
    causal_attention: Callable
    recurrent_linear_attention: Callable
    rope_forward: Callable
    mha_forward: Callable
    swiglu_forward: Callable
    cross_entropy: Callable

    def __post_init__(self):
        for field in fields(self):
            if not callable(getattr(self, field.name)):
                raise TypeError(f"Run the {field.name} implementation cell first.")

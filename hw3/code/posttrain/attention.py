"""Provided causal attention for the pretrained GPT-2 model."""

from torch.nn import functional as F


def multi_head_self_attention(q, k, v, mask, attention_dropout, attention_mask=None):
    """Inputs: [B, H, T, d]; attention_mask marks valid input tokens [B, T]."""
    allowed = mask.bool()
    if attention_mask is not None:
        allowed = allowed & attention_mask[:, None, None, :].bool()
    dropout = getattr(attention_dropout, "p", 0.0) if attention_dropout.training else 0.0
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=dropout)

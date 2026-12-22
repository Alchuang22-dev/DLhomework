"""Part Two models using student functions from the notebook."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .implementations import PretrainImplementations


@dataclass
class ModelConfig:
    """Model dimensions and numerical settings for Part Two.
    
    Parameters
    ----------
    vocab_size : int, optional
        Number of token IDs, including EOS. Default is 10000.
    dim : int, optional
        Hidden-state width, divisible by n_heads. Default is 512.
    n_layers : int, optional
        Number of residual blocks. Default is 4.
    n_heads : int, optional
        Attention heads per block. Default is 16.
    ff_dim : int, optional
        SwiGLU intermediate width. Default is 1344.
    max_seq_len : int, optional
        Maximum RoPE position count. Default is 256.
    rope_theta : float, optional
        RoPE frequency base. Default is 10000.0.
    norm_eps : float, optional
        Positive RMSNorm stability constant. Default is 1e-5.
    linear_eps : float, optional
        Positive linear-attention denominator constant. Default is 1e-6.
    """
    vocab_size: int = 10000
    dim: int = 512
    n_layers: int = 4
    n_heads: int = 16
    ff_dim: int = 1344
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    linear_eps: float = 1e-6




def _initial_state(k, v, state):
    """Return supplied recurrence state or create zero state.
    
    Parameters
    ----------
    k : torch.Tensor, shape (B, H, T, d_k)
        Key features defining batch size B, head count H, key dimension d_k,
        dtype and device for zero state. T is chunk length.
    v : torch.Tensor, shape (B, H, T, d_v)
        Values defining the value dimension d_v.
    state : tuple of torch.Tensor or None
        Existing (S, z), returned unchanged. None creates zero tensors.
    
    Returns
    -------
    S : torch.Tensor, shape (B, H, d_k, d_v)
        Accumulated key-value products before the current chunk.
    z : torch.Tensor, shape (B, H, d_k)
        Accumulated keys before the current chunk.
    """
    if state is not None:
        return state
    return (k.new_zeros(*k.shape[:2], k.shape[-1], v.shape[-1]),
            k.new_zeros(*k.shape[:2], k.shape[-1]))




def parallel_linear_attention(q, k, v, state=None, eps=1e-6):
    """Compute linear attention with parallel causal weights.
    
    Parameters
    ----------
    q : torch.Tensor, shape (B, H, T, d_k)
        Positive query features. B is batch size, H is head count,
        T is chunk length, and d_k is the key dimension.
    k : torch.Tensor, shape (B, H, T, d_k)
        Positive key features, with the same dtype and device as q.
    v : torch.Tensor, shape (B, H, T, d_v)
        Value vectors, where d_v is the value dimension.
    state : tuple of torch.Tensor or None, optional
        Previous (S, z) of shapes (B, H, d_k, d_v) and (B, H, d_k),
        matching the input dtype and device. None starts from zeros.
    eps : float, optional
        Positive constant added to the normalization denominator.
        Default is 1e-6.
    
    Returns
    -------
    output : torch.Tensor, shape (B, H, T, d_v)
        Causal output including the current token at each position.
    final_state : tuple of torch.Tensor
        Updated (S, z), with the same shapes as the input state.
    
    Notes
    -----
    This is equivalent to the recurrence but materializes (B, H, T, T)
    weights. It is not a linear-memory training kernel.
    """
    s0, z0 = _initial_state(k, v, state)
    weights = q @ k.transpose(-2, -1)
    allowed = torch.ones(q.shape[-2], k.shape[-2], device=q.device,
                         dtype=torch.bool).tril()
    weights = weights.masked_fill(~allowed, 0.0)
    numerator = weights @ v
    denominator = weights.sum(dim=-1, keepdim=True)
    if state is not None:
        numerator = numerator + q @ s0
        denominator = denominator + (q * z0.unsqueeze(-2)).sum(-1, keepdim=True)
    output = numerator / (denominator + eps)
    return output, (s0 + k.transpose(-2, -1) @ v, z0 + k.sum(dim=-2))


class RMSNorm(nn.Module):
    """Root-mean-square normalization."""

    def __init__(self, dim, eps=1e-5):
        """Create normalization over the last tensor dimension.
        
        Parameters
        ----------
        dim : int
            Last-dimension width and number of learned scale parameters.
        eps : float, optional
            Positive stability constant. Default is 1e-5.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        """Normalize each vector along its last dimension.
        
        Parameters
        ----------
        x : torch.Tensor, shape (..., D)
            Floating-point vectors; D matches the configured width.
        
        Returns
        -------
        output : torch.Tensor, shape (..., D)
            Normalized vectors multiplied by the learned scale.
        """
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE tables for adjacent coordinate pairs."""

    def __init__(self, dim, max_seq_len=256, theta=10000.0, *, implementations):
        """Create the RoPE sine and cosine tables.
        
        Parameters
        ----------
        dim : int
            Positive, even head dimension.
        max_seq_len : int, optional
            Number of positions in each table. Default is 256.
        theta : float, optional
            RoPE frequency base. Default is 10000.0.
        implementations : PretrainImplementations
            Collection containing the student rope_forward function.
        """
        super().__init__()
        self.implementations = implementations
        if dim <= 0 or dim % 2:
            raise ValueError("RoPE requires a positive, even head dimension")
        inv_freq = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.arange(max_seq_len, dtype=torch.float32)[:, None] * inv_freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, position_offset=0):
        """Call the student's RoPE implementation.
        
        Parameters
        ----------
        x : torch.Tensor, shape (B, H, T, d)
            Query or key vectors: batch size B, head count H, sequence length T
            and even head dimension d.
        position_offset : int, optional
            Zero-based position of the first token. Default is 0; all positions
            must fit within the stored tables.
        
        Returns
        -------
        output : torch.Tensor, shape (B, H, T, d)
            Rotated vectors with x's dtype and device.
        """
        end = position_offset + x.shape[-2]
        if position_offset < 0 or end > self.cos.shape[0]:
            raise ValueError("Positions exceed the configured RoPE context")
        return self.implementations.rope_forward(self, x, position_offset)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, mixer="transformer", *, implementations):
        """Create attention projections and its student implementation hooks.
        
        Parameters
        ----------
        config : ModelConfig
            Hidden width, head count, RoPE settings and linear-attention epsilon.
        mixer : {"transformer", "linear"}, optional
            Attention rule. Default is "transformer".
        implementations : PretrainImplementations
            Collection containing the student's attention, RoPE and MHA functions.
        """
        super().__init__()
        self.implementations = implementations
        if mixer not in ("transformer", "linear"):
            raise ValueError(f"Unknown mixer: {mixer}")
        if config.n_heads <= 0 or config.dim % config.n_heads:
            raise ValueError("Model dimension must be divisible by head count")
        self.mixer = mixer
        self.n_heads = config.n_heads
        self.head_dim = config.dim // config.n_heads
        self.eps = config.linear_eps
        self.q_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.out_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.max_seq_len, config.rope_theta, implementations=implementations)

    def attend(self, q, k, v, linear_backend="parallel"):
        """Apply the model's attention rule to separate heads.
        
        Parameters
        ----------
        q : torch.Tensor, shape (B, H, T, d)
            Query vectors after RoPE. B is batch size, H is head count,
            T is sequence length, and d is head dimension.
        k : torch.Tensor, shape (B, H, T, d)
            Key vectors after RoPE, with the same dtype and device as q.
        v : torch.Tensor, shape (B, H, T, d)
            Value vectors without RoPE.
        linear_backend : {"parallel", "recurrent"}, optional
            Linear-attention implementation; ignored for the Transformer.
            Default is "parallel".
        
        Returns
        -------
        output : torch.Tensor, shape (B, H, T, d)
            Attention output. For the linear model, this method applies the
            positive feature map to Q/K before calling the selected kernel.
        """
        if self.mixer == "transformer":
            return self.implementations.causal_attention(q, k, v)
        q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
        if linear_backend == "parallel":
            output, _ = parallel_linear_attention(q, k, v, eps=self.eps)
        elif linear_backend == "recurrent":
            output, _ = self.implementations.recurrent_linear_attention(q, k, v, eps=self.eps)
        else:
            raise ValueError(f"Unknown linear backend: {linear_backend}")
        return output

    def forward(self, x, position_offset=0, linear_backend="parallel"):
        """Call the student's multi-head attention implementation.
        
        Parameters
        ----------
        x : torch.Tensor, shape (B, T, D)
            Floating-point hidden states: batch size B, sequence length T,
            and model dimension D.
        position_offset : int, optional
            Zero-based position of the first token for RoPE. Default is 0.
        linear_backend : {"parallel", "recurrent"}, optional
            Linear-attention implementation; ignored for the Transformer.
            Default is "parallel".
        
        Returns
        -------
        output : torch.Tensor, shape (B, T, D)
            Attention output after merging heads and the output projection.
        """
        return self.implementations.mha_forward(self, x, position_offset, linear_backend)


class SwiGLU(nn.Module):
    def __init__(self, dim, ff_dim, *, implementations):
        """Create the gate, value and output projections for SwiGLU.
        
        Parameters
        ----------
        dim : int
            Input and output hidden-state width.
        ff_dim : int
            Intermediate width of the gate and value projections.
        implementations : PretrainImplementations
            Collection containing the student swiglu_forward function.
        """
        super().__init__()
        self.implementations = implementations
        self.gate_proj = nn.Linear(dim, ff_dim, bias=False)
        self.up_proj = nn.Linear(dim, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x):
        """Call the student's SwiGLU implementation.
        
        Parameters
        ----------
        x : torch.Tensor, shape (B, T, D)
            Floating-point hidden states: batch size B, sequence length T,
            and model dimension D.
        
        Returns
        -------
        output : torch.Tensor, shape (B, T, D)
            Position-wise feed-forward output.
        """
        return self.implementations.swiglu_forward(self, x)


class TransformerBlock(nn.Module):
    """Pre-norm block with two residual connections."""

    def __init__(self, config, mixer="transformer", *, implementations):
        """Create one pre-norm residual block.
        
        Parameters
        ----------
        config : ModelConfig
            Attention, feed-forward, normalization and context settings.
        mixer : {"transformer", "linear"}, optional
            Attention rule. Default is "transformer".
        implementations : PretrainImplementations
            Current student functions used by the block's submodules.
        """
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention = CausalSelfAttention(config, mixer, implementations=implementations)
        self.ff_norm = RMSNorm(config.dim, config.norm_eps)
        self.ff = SwiGLU(config.dim, config.ff_dim, implementations=implementations)

    def forward(self, x, position_offset=0, linear_backend="parallel"):
        """Apply attention and feed-forward residual updates.
        
        Parameters
        ----------
        x : torch.Tensor, shape (B, T, D)
            Hidden states: batch size B, sequence length T and model dimension D.
        position_offset : int, optional
            Zero-based first-token position for RoPE. Default is 0.
        linear_backend : {"parallel", "recurrent"}, optional
            Linear-attention implementation; ignored for the Transformer.
            Default is "parallel".
        
        Returns
        -------
        output : torch.Tensor, shape (B, T, D)
            Hidden states after both residual updates.
        """
        h = x + self.attention(self.attn_norm(x), position_offset, linear_backend)
        return h + self.ff(self.ff_norm(h))


class LanguageModel(nn.Module):
    """Return next-token logits of shape [B, T, V]."""

    def __init__(self, config=None, mixer="transformer", *, implementations):
        """Create a language model using the supplied student implementations.
        
        Parameters
        ----------
        config : ModelConfig or None, optional
            Vocabulary, dimensions, context length and numerical settings.
            None uses ModelConfig defaults.
        mixer : {"transformer", "linear"}, optional
            Attention rule used in all blocks. Default is "transformer".
        implementations : PretrainImplementations
            Six current student functions, supplied as a keyword argument.
        """
        super().__init__()
        self.config = config or ModelConfig()
        self.mixer = mixer
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(self.config, mixer, implementations=implementations) for _ in range(self.config.n_layers)
        ])
        self.final_norm = RMSNorm(self.config.dim, self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.dim, self.config.vocab_size, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, position_offset=0, linear_backend="parallel"):
        """Compute next-token logits for a token sequence.
        
        Parameters
        ----------
        input_ids : torch.Tensor, shape (B, T)
            Integer token IDs on the model's device. B is batch size and T is
            sequence length; every ID must be in [0, config.vocab_size).
        position_offset : int, optional
            Zero-based position of the first token for RoPE. The sequence must
            fit within config.max_seq_len. Default is 0.
        linear_backend : {"parallel", "recurrent"}, optional
            Linear-attention implementation; ignored for the Transformer.
            Default is "parallel". State is not retained between forward calls.
        
        Returns
        -------
        logits : torch.Tensor, shape (B, T, V)
            Unnormalized next-token scores, where V is config.vocab_size.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T]")
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, position_offset, linear_backend)
        return self.lm_head(self.final_norm(x))

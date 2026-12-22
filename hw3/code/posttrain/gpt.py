"""GPT-2 model compatible with the supplied checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import multi_head_self_attention
from .tokenizer import TiktokenTokenizer


class MaskedMultiheadSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.embedding_dim % cfg.n_heads:
            raise ValueError("Embedding dimension must be divisible by the head count.")
        self.cfg = cfg
        self.qkv_projection = nn.Linear(cfg.embedding_dim, 3 * cfg.embedding_dim, bias=cfg.use_bias)
        self.output_projection = nn.Linear(cfg.embedding_dim, cfg.embedding_dim, bias=cfg.use_bias)
        self.attention_dropout = nn.Dropout(cfg.dropout_rate)
        self.output_dropout = nn.Dropout(cfg.dropout_rate)
        mask = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool).tril()
        self.register_buffer("mask", mask[None, None], persistent=False)

    def _project(self, x):
        batch, length, dim = x.shape
        return tuple(value.reshape(batch, length, self.cfg.n_heads, dim // self.cfg.n_heads)
                     .transpose(1, 2) for value in self.qkv_projection(x).chunk(3, dim=-1))

    def _merge(self, output, shape):
        return self.output_dropout(self.output_projection(output.transpose(1, 2).reshape(shape)))

    def forward(self, x, attention_mask=None):
        length = x.shape[1]
        q, k, v = self._project(x)
        output = multi_head_self_attention(q, k, v, self.mask[:, :, :length, :length],
                                           self.attention_dropout, attention_mask)
        return self._merge(output, x.shape)

    def cached_forward(self, x, attention_mask, past):
        q, k, v = self._project(x)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        length = k.shape[2]
        causal = self.mask[:, :, length - x.shape[1]:length, :length]
        output = multi_head_self_attention(q, k, v, causal, self.attention_dropout,
                                           attention_mask)
        return self._merge(output, x.shape), (k, v)


class FeedForwardNetworks(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.embedding_dim, 4 * cfg.embedding_dim, bias=cfg.use_bias)
        self.fc2 = nn.Linear(4 * cfg.embedding_dim, cfg.embedding_dim, bias=cfg.use_bias)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x), approximate="tanh")))


class TransformerDecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.embedding_dim, elementwise_affine=cfg.use_bias)
        self.mmsa = MaskedMultiheadSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.embedding_dim, elementwise_affine=cfg.use_bias)
        self.ffn = FeedForwardNetworks(cfg)

    def forward(self, x, attention_mask=None):
        x = x + self.mmsa(self.ln1(x), attention_mask)
        return x + self.ffn(self.ln2(x))


class TransformerDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_layer = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        # Keep this spelling to load the supplied checkpoints unchanged.
        self.postion_embedding_layer = nn.Embedding(cfg.block_size, cfg.embedding_dim)
        self.input_dropout = nn.Dropout(cfg.dropout_rate)
        self.decoder_blocks = nn.ModuleList([TransformerDecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln = nn.LayerNorm(cfg.embedding_dim, elementwise_affine=cfg.use_bias)

    def forward(self, ids, attention_mask=None):
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.cfg.block_size:
            raise ValueError("Input must have shape [B, T] within the model context length.")
        if attention_mask is not None and attention_mask.shape != ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        if attention_mask is not None:
            positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        x = self.input_dropout(self.token_embedding_layer(ids) + self.postion_embedding_layer(positions))
        for block in self.decoder_blocks:
            x = block(x, attention_mask)
        return self.ln(x)


class GPT(nn.Module):
    def __init__(self, cfg):
        """Create the GPT-2 model and load its local tokenizer.
        
        Parameters
        ----------
        cfg : TrainingConfig
            GPT-2 architecture, dropout, vocabulary and context settings.
            Constructing this class does not load pretrained weights.
        """
        super().__init__()
        self.cfg = cfg
        self.tokenizer = TiktokenTokenizer("gpt2")
        self.transformer = TransformerDecoder(cfg)
        self.lm_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        """Compute GPT-2 next-token logits.
        
        Parameters
        ----------
        input_ids : torch.Tensor, shape (B, T)
            Integer token IDs on the model's device. B is batch size and T is
            sequence length, at most cfg.block_size.
        attention_mask : torch.Tensor of shape (B, T) or None, optional
            Boolean or 0/1 input mask: True/1 marks real tokens and False/0
            marks padding. None treats all tokens as real. Default is None.
        
        Returns
        -------
        logits : torch.Tensor, shape (B, T, V)
            Unnormalized next-token scores, where V is cfg.vocab_size.
        """
        return self.lm_head(self.transformer(input_ids, attention_mask))

    @torch.no_grad()
    def cached_next_logits(self, input_ids, attention_mask, past=None):
        """Prefill or decode with KV caches. The mask covers past and current tokens."""
        decoder = self.transformer
        length = input_ids.shape[1]
        positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -length:]
        x = decoder.input_dropout(decoder.token_embedding_layer(input_ids) +
                                  decoder.postion_embedding_layer(positions))
        old_states = [None] * len(decoder.decoder_blocks) if past is None else past
        states = []
        for block, previous in zip(decoder.decoder_blocks, old_states):
            attention, state = block.mmsa.cached_forward(block.ln1(x), attention_mask, previous)
            x = x + attention
            x = x + block.ffn(block.ln2(x))
            states.append(state)
        return self.lm_head(decoder.ln(x[:, -1])), states

    def get_log_p(self, input_ids, attention_mask=None):
        """Sum next-token log-probabilities for each complete sequence.
        
        Parameters
        ----------
        input_ids : torch.Tensor, shape (B, T)
            Integer token IDs on the model's device, including prompt and
            response. B is batch size; T must be at least 2 and T - 1 must
            fit the model context.
        attention_mask : torch.Tensor of shape (B, T) or None, optional
            Boolean or 0/1 mask aligned with input_ids, including prompt and EOS.
            True/1 marks real tokens; False/0 marks padding. None treats all
            positions as real. Default is None.
        
        Returns
        -------
        log_prob : torch.Tensor, shape (B,)
            Sequence log-probability sums over valid next-token transitions.
            A transition counts only when both its input and target are real.
            The first token has no preceding context and is not scored.
        
        Notes
        -----
        Shifts inputs and targets internally. Scores the full sequence, not
        only the response. Gradient tracking follows the caller's context;
        call the reference model without gradients during DPO.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] < 2:
            raise ValueError("Sequence log-probabilities require at least two tokens.")
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        logits = self(input_ids[:, :-1], mask[:, :-1])
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
        targets = mask[:, 1:] & mask[:, :-1]
        return (token_log_probs * targets).sum(dim=-1)

    @classmethod
    def from_pretrained(cls, cfg, ckpt):
        """Load the supplied GPT-2 or a saved fine-tuning checkpoint on CPU.
        
        Parameters
        ----------
        cfg : TrainingConfig
            Model settings whose architecture matches the saved weights.
        ckpt : str or pathlib.Path
            File containing a state dictionary, either directly or under the
            model_state_dict key.
        
        Returns
        -------
        model : GPT
            Loaded model on CPU. Move it to the desired device and set eval()
            for inference.
        """
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = saved.get("model_state_dict", saved)
        # Old checkpoints included a causal-mask buffer; rebuild it correctly.
        state = {name: value for name, value in state.items() if not name.endswith(".mmsa.mask")}
        model = cls(cfg)
        model.load_state_dict(state, strict=True)
        return model

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, temperature=1.0, top_k=None):
        """Sample continuations from the most recent context window.
        
        Parameters
        ----------
        ids : torch.Tensor, shape (B, T)
            Nonempty prompt token IDs on the model's device. B is batch size
            and T is the initial prompt length.
        max_new_tokens : int
            Number of tokens to append to each prompt.
        temperature : float, optional
            Positive sampling temperature. Default is 1.0.
        top_k : int or None, optional
            Retain the top k logits at each step; k must be positive.
            None uses all vocabulary logits. Default is None.
        
        Returns
        -------
        output_ids : torch.Tensor, shape (B, T + max_new_tokens)
            Prompt and sampled token IDs on the same device as ids.
        
        Notes
        -----
        Uses a full forward pass per token and crops its input to cfg.block_size.
        Does not stop at EOS. Gradients are disabled; set eval() before calling
        to disable dropout.
        """
        if temperature <= 0 or (top_k is not None and top_k < 1):
            raise ValueError("temperature and top_k must be positive.")
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.cfg.block_size:])[:, -1] / temperature
            if top_k is not None:
                threshold = logits.topk(min(top_k, logits.shape[-1])).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            token = torch.multinomial(logits.softmax(-1), 1)
            ids = torch.cat((ids, token), dim=1)
        return ids

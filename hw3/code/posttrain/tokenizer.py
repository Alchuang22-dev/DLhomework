"""GPT-2 tokenizer, independent of Part One."""

from functools import lru_cache
from pathlib import Path

import tiktoken
from tiktoken.load import data_gym_to_mergeable_bpe_ranks
from tiktoken_ext.openai_public import r50k_pat_str
import torch


@lru_cache(maxsize=1)
def gpt2_encoding():
    directory = Path(__file__).resolve().parents[1] / "model/gpt2_tokenizer"
    ranks = data_gym_to_mergeable_bpe_ranks(
        str(directory / "vocab.bpe"), str(directory / "encoder.json"))
    return tiktoken.Encoding(name="gpt2", explicit_n_vocab=50257,
                            pat_str=r50k_pat_str, mergeable_ranks=ranks,
                            special_tokens={"<|endoftext|>": 50256})


class TiktokenTokenizer:
    def __init__(self, name="gpt2"):
        if name != "gpt2":
            raise ValueError("This assignment uses the supplied GPT-2 tokenizer.")
        self.enc = gpt2_encoding()
        self.pad_token = self.enc.eot_token
        self.eos_token = self.enc.eot_token

    def encode(self, text):
        return self.enc.encode(text, allowed_special={"<|endoftext|>"})

    def decode(self, ids):
        return self.enc.decode(ids)

    def __call__(self, text, max_length=None, padding=None, truncation=False,
                 return_tensors=None):
        if (truncation or padding == "max_length") and (max_length is None or max_length < 1):
            raise ValueError("A positive max_length is required for truncation or padding.")
        ids = self.encode(text)
        if truncation:
            ids = ids[:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            if len(ids) > max_length:
                raise ValueError("Text exceeds max_length; enable truncation.")
            mask += [0] * (max_length - len(ids))
            ids += [self.pad_token] * (max_length - len(ids))
        if return_tensors == "pt":
            ids = torch.tensor(ids, dtype=torch.long)
            mask = torch.tensor(mask, dtype=torch.bool)
        return {"input_ids": ids, "attention_mask": mask}

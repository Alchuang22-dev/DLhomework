"""Inspect token IDs, byte boundaries and decoded text."""

import json
from pathlib import Path

from .bpe import ByteBPETokenizer


def inspect_text(text, tokenizer=None, baseline=False):
    """Inspect tokenization and verify exact decoding.
    
    Parameters
    ----------
    text : str
        Input text, including any Unicode characters.
    tokenizer : str or pathlib.Path or None, optional
        BPE tokenizer file. None uses outputs/part_one/tokenizer.json.
        Ignored when baseline is True.
    baseline : bool, optional
        Use one token per byte instead of BPE. Default is False.
    
    Returns
    -------
    result : dict
        Original text, token IDs, readable token labels, hexadecimal token
        bytes, decoded text and the roundtrip_ok flag.
    """
    from types import SimpleNamespace
    args = SimpleNamespace(text=text, tokenizer=Path(tokenizer) if tokenizer else Path(__file__).resolve().parents[1] / "outputs/part_one/tokenizer.json", baseline=baseline)
    tok = ByteBPETokenizer.byte_level() if args.baseline else ByteBPETokenizer.load(args.tokenizer)
    result = tok.show(args.text)
    return result

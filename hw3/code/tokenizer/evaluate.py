"""Compare a saved BPE tokenizer with the byte baseline on held-out text."""

import csv
import json
from pathlib import Path

from .bpe import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def evaluate_tokenizer(tokenizer, eval_file=None, out=None):
    """Compare a saved BPE tokenizer with the byte baseline.
    
    Parameters
    ----------
    tokenizer : str or pathlib.Path
        Path to the tokenizer.json saved by train_bpe.
    eval_file : str or pathlib.Path or None, optional
        UTF-8 evaluation file. None uses the supplied data/eval.txt.
    out : str or pathlib.Path or None, optional
        Directory for comparison.csv and samples.json. None uses the
        tokenizer file's directory; existing exports are replaced.
    
    Returns
    -------
    comparison : list of dict
        One row per tokenizer, with tokenizer name, vocab_size, utf8_bytes,
        token_count and bytes_per_token. EOS is not added to the text.
    """
    from types import SimpleNamespace
    args = SimpleNamespace(tokenizer=Path(tokenizer), eval_file=Path(eval_file) if eval_file else ROOT / "data/eval.txt",
                           out=Path(out) if out else None)
    if not args.tokenizer.is_file():
        raise ValueError("Tokenizer not found; run the BPE training cell first.")
    if not args.eval_file.is_file():
        raise ValueError("Evaluation text missing; extract hw3_data_model.zip into code/ to restore data/eval.txt.")
    raw = args.eval_file.read_bytes()
    if not raw:
        raise ValueError("Evaluation text must not be empty.")
    text = raw.decode("utf-8")
    bpe = ByteBPETokenizer.load(args.tokenizer)
    saved = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    bpe_size = saved.get("metadata", {}).get("total_vocab_size", len(bpe.vocab))
    baseline = ByteBPETokenizer.byte_level()

    # Keep the vocabulary fixed. Both tokenizers see the same text, without EOS.
    comparison, examples = [], []
    example_texts = ["Once upon a time, a little girl found a red ball.", "Café 和小猫一起玩。🙂"]
    for name, tok, size in [("Byte baseline", baseline, 256), ("BPE", bpe, bpe_size)]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        comparison.append({"tokenizer": name, "vocab_size": size,
                           "utf8_bytes": len(raw), "token_count": len(ids),
                           "bytes_per_token": len(raw) / len(ids)})
        for example in example_texts:
            sample = tok.show(example)
            assert sample["roundtrip_ok"]
            examples.append({"tokenizer": name, **sample})

    out = args.out or args.tokenizer.parent
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    (out / "samples.json").write_text(
        json.dumps({"examples": examples}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluation results: {out}")
    return comparison

"""Train BPE on the full training file and save the tokenizer."""

import json
from pathlib import Path
import time

from .bpe import ByteBPETokenizer
from .trainer import counts_from_documents, train_bpe_incremental

ROOT = Path(__file__).resolve().parents[1]
MARKER = b"<|endoftext|>"


def read_documents(path, stats):
    """Stream every document; preserve whitespace and the final unmarked text.

    Document markers separate texts and do not contribute to BPE merge counts.
    The buffer holds at most a chunk plus one unfinished document.
    """
    buffer = b""
    next_progress = 256_000_000
    total = path.stat().st_size
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            stats["bytes"] += len(chunk)
            parts = (buffer + chunk).split(MARKER)
            buffer = parts.pop()
            for raw in parts:
                if raw:
                    text = raw.decode("utf-8")
                    stats["documents"] += int(bool(text.strip()))
                    yield text
            if stats["bytes"] >= next_progress:
                print(f"Reading training text: {stats['bytes'] / total:.0%}", flush=True)
                next_progress += 256_000_000
        if buffer:
            text = buffer.decode("utf-8")
            stats["documents"] += int(bool(text.strip()))
            yield text


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_bpe(train_file=None, out=None, vocab_size=10000):
    """Train byte-level BPE and save its vocabulary and merge rules.
    
    Parameters
    ----------
    train_file : str or pathlib.Path or None, optional
        UTF-8 training file, with documents separated by <|endoftext|>.
        None uses data/TinyStoriesV2-GPT4-train.txt under the project root.
    out : str or pathlib.Path or None, optional
        New or empty output directory. None uses outputs/part_one.
    vocab_size : int, optional
        Maximum vocabulary size, including 256 byte tokens and one reserved
        EOS token. Must be at least 257; default is 10000.
    
    Returns
    -------
    output_dir : pathlib.Path
        Directory containing tokenizer.json and run.json.
    
    Notes
    -----
    Reads the full corpus and trains on CPU. Existing results are not
    replaced. Vocabulary growth may stop early if no merge pairs remain.
    """
    from types import SimpleNamespace
    args = SimpleNamespace(train_file=Path(train_file) if train_file else ROOT / "data/TinyStoriesV2-GPT4-train.txt",
                           out=Path(out) if out else ROOT / "outputs/part_one", vocab_size=vocab_size)
    if not args.train_file.is_file():
        raise ValueError("Extract TinyStoriesV2-GPT4-train.txt into data/ or set TRAIN_FILE in the notebook.")
    if args.vocab_size < 257:
        raise ValueError("The vocabulary needs 256 base bytes and one reserved EOS.")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Output directory is not empty; choose a new RUN_NAME or use the view-results cell.")

    started = time.perf_counter()
    stats = {"bytes": 0, "documents": 0}
    print("Training BPE on the complete training file (CPU)...", flush=True)
    counts = counts_from_documents(read_documents(args.train_file, stats))
    if not stats["documents"]:
        raise ValueError("The training file contains no text.")
    vocab, merges = train_bpe_incremental(counts, args.vocab_size - 1, progress=True)
    bpe = ByteBPETokenizer(vocab, merges)
    training_seconds = time.perf_counter() - started
    args.out.mkdir(parents=True, exist_ok=True)
    bpe.save(args.out / "tokenizer.json")
    saved = json.loads((args.out / "tokenizer.json").read_text(encoding="utf-8"))
    saved["metadata"] = {"ordinary_vocab_size": len(vocab), "eos_id": len(vocab),
                         "eos_token": "<|endoftext|>", "total_vocab_size": len(vocab) + 1}
    write_json(args.out / "tokenizer.json", saved)
    write_json(args.out / "run.json", {"train_file": args.train_file.name,
                                      "train_bytes": stats["bytes"], "train_documents": stats["documents"],
                                      "requested_vocab_size": args.vocab_size,
                                      "training_seconds": training_seconds})
    print(f"Training took {training_seconds:.1f} seconds. Results: {args.out}")
    return args.out

"""Encode the fixed TinyStories splits with the supplied reference tokenizer."""

from array import array
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from tokenizer.bpe import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data/pretraining"
MARKER = "<|endoftext|>"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_stories(path, ranges):
    """Read selected complete stories without loading the source into memory."""
    index, current = 0, 0
    buffer = ""
    with path.open("r", encoding="utf-8", newline="") as source:
        while chunk := source.read(1 << 16):
            buffer += chunk
            while MARKER in buffer:
                story, buffer = buffer.split(MARKER, 1)
                while current < len(ranges) and index > ranges[current][1]:
                    current += 1
                if current == len(ranges):
                    return
                if ranges[current][0] <= index <= ranges[current][1]:
                    story = story.strip("\r\n")
                    if not story:
                        raise ValueError(f"Selected document {index} in {path.name} is empty.")
                    yield story
                index += 1
    # An unterminated final record may be incomplete and is not selected.


def encode_split(path, spec, tokenizer, eos_id, output):
    ids = array("H")
    documents = 0
    for story in selected_stories(path, spec["document_ranges"]):
        encoded = tokenizer.encode(story)
        if tokenizer.decode(encoded) != story:
            raise ValueError(f"Tokenizer round-trip failed in {path.name}.")
        ids.extend(encoded)
        ids.append(eos_id)
        documents += 1
        if documents % 25000 == 0:
            print(f"{path.name}: encoded {documents:,} stories", flush=True)
    if documents != spec["documents"] or len(ids) != spec["tokens"]:
        raise ValueError(f"Unexpected document/token count for {path.name}.")
    tokens = np.asarray(ids, dtype="<u2")
    np.save(output, tokens, allow_pickle=False)
    if file_hash(output) != spec["sha256"]:
        raise ValueError(f"Encoded {path.name} does not match the reference split.")
    return {"file": spec["output"], "tokens": len(tokens), "documents": documents,
            "dtype": "uint16", "sha256": spec["sha256"]}


def validate_spec(spec):
    if spec.get("format") != "hw3-pretraining-splits-v1":
        raise ValueError("Unsupported data split specification.")
    for split in ("train", "valid"):
        entry = spec["splits"][split]
        previous = -1
        count = 0
        for start, end in entry["document_ranges"]:
            if not (isinstance(start, int) and isinstance(end, int)
                    and previous < start <= end):
                raise ValueError(f"Invalid document ranges for {split}.")
            count += end - start + 1
            previous = end
        if not count or count != entry["documents"]:
            raise ValueError(f"Invalid document count for {split}.")


def prepare_data(train_file=None, valid_file=None, out=None):
    """Verify and encode the fixed TinyStories splits, or reuse valid outputs.
    
    Parameters
    ----------
    train_file : str or pathlib.Path or None, optional
        Supplied training corpus. None uses data/TinyStoriesV2-GPT4-train.txt.
    valid_file : str or pathlib.Path or None, optional
        Supplied validation corpus. None uses data/TinyStoriesV2-GPT4-valid.txt.
    out : str or pathlib.Path or None, optional
        Prepared-data directory. None uses data/pretraining. Existing cached
        files are reused only if their hashes and metadata match the split.
    
    Returns
    -------
    data_dir : pathlib.Path
        Directory containing train_tokens.npy, valid_tokens.npy,
        reference_tokenizer.json and manifest.json.
    
    Notes
    -----
    The tokenizer and split specification always come from the supplied
    project data/pretraining directory. Source files must match the
    prescribed dataset; incomplete or inconsistent outputs raise ValueError.
    """
    from types import SimpleNamespace
    args = SimpleNamespace(train_file=Path(train_file) if train_file else ROOT / "data/TinyStoriesV2-GPT4-train.txt",
                           valid_file=Path(valid_file) if valid_file else ROOT / "data/TinyStoriesV2-GPT4-valid.txt",
                           out=Path(out) if out else ASSETS)
    spec = json.loads((ASSETS / "splits.json").read_text(encoding="utf-8"))
    validate_spec(spec)
    tokenizer_path = ASSETS / "reference_tokenizer.json"
    if file_hash(tokenizer_path) != spec["tokenizer"]["sha256"]:
        raise ValueError("The supplied reference tokenizer has changed.")
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    eos_id = spec["tokenizer"]["eos_id"]
    if set(tokenizer.vocab) != set(range(eos_id)):
        raise ValueError("The reference tokenizer has unexpected vocabulary IDs.")
    generated = ["train_tokens.npy", "valid_tokens.npy", "manifest.json"]
    if any((args.out / name).exists() for name in generated):
        if not all((args.out / name).is_file() for name in generated):
            raise ValueError("Prepared data is incomplete; use a new data directory.")
        manifest = json.loads((args.out / "manifest.json").read_text())
        for split in ("train", "valid"):
            expected = spec["splits"][split]
            record = manifest["splits"][split]
            if (file_hash(args.out / expected["output"]) != expected["sha256"]
                    or record["sha256"] != expected["sha256"] or record["tokens"] != expected["tokens"]):
                raise ValueError("Prepared data differs from the supplied split; use a new data directory.")
        if (manifest["tokenizer"] != spec["tokenizer"] or manifest["revision"] != spec["revision"]
                or file_hash(args.out / "reference_tokenizer.json") != spec["tokenizer"]["sha256"]):
            raise ValueError("Prepared tokenizer or dataset revision differs from the supplied materials.")
        print(f"Reusing verified prepared data: {args.out}")
        return args.out
    destination_tokenizer = args.out / "reference_tokenizer.json"
    if (destination_tokenizer.exists()
            and file_hash(destination_tokenizer) != spec["tokenizer"]["sha256"]):
        raise ValueError("Output directory contains a different tokenizer.")

    paths = {"train": args.train_file, "valid": args.valid_file}
    for split, path in paths.items():
        expected = spec["splits"][split]["source"]
        if not path.is_file():
            raise ValueError(f"Extract {expected['filename']} from the materials archive into data/ "
                             f"or set the corresponding data path in the notebook.")
        print(f"Checking {path.name}...", flush=True)
        if (path.stat().st_size != expected["size_bytes"]
                or file_hash(path) != expected["sha256"]):
            raise ValueError(f"{path.name} does not match the supplied dataset version. "
                             "Extract it again from hw3_data_model.zip.")

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=args.out) as temporary:
        staging = Path(temporary)
        prepared = {}
        for split, path in paths.items():
            entry = spec["splits"][split]
            prepared[split] = encode_split(path, entry, tokenizer, eos_id,
                                           staging / entry["output"])
        manifest = {"dataset": spec["dataset"], "revision": spec["revision"],
                    "tokenizer": spec["tokenizer"], "splits": prepared,
                    "selection": spec["selection"]}
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(tokenizer_path, staging / "reference_tokenizer.json")
        if any((args.out / name).exists() for name in generated):
            raise ValueError("Output files appeared during preparation; use a new output directory.")
        # Publish the manifest last, after both arrays have been verified.
        names = ["train_tokens.npy", "valid_tokens.npy"]
        if not destination_tokenizer.exists():
            names.append("reference_tokenizer.json")
        names.append("manifest.json")
        for name in names:
            (staging / name).replace(args.out / name)
    print(f"Prepared data: {args.out}")
    return args.out

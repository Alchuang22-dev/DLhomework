"""Prepare the small IMDb subsets and load the frozen sentiment reward model."""

from dataclasses import dataclass
from array import array
import hashlib
from html import unescape
from pathlib import Path
import random
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch


IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
IMDB_URL = f"https://huggingface.co/datasets/stanfordnlp/imdb/resolve/{IMDB_REVISION}/plain_text"
REWARD_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
REWARD_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
TRAIN_PROMPTS = (
    "My review of the movie:", "I would describe this film as follows:",
    "Here is what I thought of the movie:", "A short review of the film:",
    "My thoughts after watching the movie:", "This is my review of the film:",
    "My opinion of the movie:", "What I thought after seeing the film:",
    "A viewer's review of the movie:", "My reaction to the film:",
    "A quick movie review:", "A few words about the film:",
    "Looking back on this movie:", "My overall impression of the movie:",
    "Here are my thoughts on the film:", "Writing about the movie:",
)
EVAL_PROMPTS = (
    "My first impressions of the film:", "A review from my point of view:",
    "To sum up my experience with the film:", "What I would say about this movie:",
    "My take on the movie:", "Here is my assessment of the film:",
    "My thoughts about seeing this film:", "A brief note on the movie:",
)


@dataclass(frozen=True)
class PackedReviews:
    tokens: torch.Tensor
    block_size: int

    def __len__(self):
        return (len(self.tokens) - 1 + self.block_size - 1) // self.block_size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.block_size
        return self.tokens[start:start + self.block_size + 1]


@dataclass(frozen=True)
class ReviewData:
    sft: PackedReviews
    sft_validation: PackedReviews
    dpo: list
    validation: list
    eval_prompts: list
    manifest: dict


def load_reviews(directory, split):
    """Read a local official split, downloading it on first use if needed."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}-00000-of-00001.parquet"
    if not path.is_file():
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(f"{IMDB_URL}/{path.name}", timeout=30) as response:
                    shutil.copyfileobj(response, output)
                output.flush()
                pq.ParquetFile(temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return pq.read_table(path, columns=["text", "label"]).to_pylist()


class SentimentReward:
    """Use the positive-class probability of a frozen SST-2 classifier."""

    def __init__(self, device, local_model=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        path = str(local_model) if local_model is not None else REWARD_MODEL
        options = {"local_files_only": True} if local_model is not None else {"revision": REWARD_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, use_safetensors=True, **options,
        ).to(device)
        self.model.eval().requires_grad_(False)
        self.positive = next(key for key, name in self.model.config.id2label.items()
                             if name.upper() == "POSITIVE")

    @torch.no_grad()
    def __call__(self, texts):
        scores = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer(texts[start:start + 16], padding=True, truncation=True,
                                   max_length=128, return_tensors="pt").to(self.device)
            logits = self.model(**batch).logits.float()
            scores.extend(logits.softmax(-1)[:, self.positive].tolist())
        return scores


def _clean_review(text):
    return " ".join(re.sub(r"<br\s*/?>", " ", unescape(text), flags=re.I).split())


def _review_ids(text, tokenizer, length):
    return tokenizer.encode(" " + _clean_review(text))[:length]


def prepare_reviews(train, tokenizer, reward, *, seed, sft_count, pair_count,
                    validation_count, sft_tokens, completion_tokens,
                    validation_reviews=1000):
    """Split unique train reviews before EOS packing; never use the test split."""
    if (sft_count is not None and sft_count < 2) or min(
            pair_count, validation_count, sft_tokens, completion_tokens) < 1:
        raise ValueError("Subset sizes and token budgets must be positive.")
    if validation_reviews < 8 or validation_reviews % 2:
        raise ValueError("Use an even number of at least eight LM validation reviews.")
    rng = random.Random(seed)
    seen, unique = set(), []
    for index, row in enumerate(train):
        text = _clean_review(row["text"])
        digest = hashlib.sha256(text.encode()).hexdigest()
        if text and digest not in seen:
            seen.add(digest)
            unique.append((index, row["label"], text))

    def select(label):
        candidates = [row for row in unique if row[1] == label]
        rng.shuffle(candidates)
        return candidates

    pos_train, neg_train = select(1), select(0)
    reserved = pair_count + validation_count + validation_reviews // 2
    if min(len(pos_train), len(neg_train)) <= reserved:
        raise ValueError("The IMDb train split has too few reviews for the requested subsets.")
    dpo_pos, dpo_neg = pos_train[:pair_count], neg_train[:pair_count]
    val_pos = pos_train[pair_count:pair_count + validation_count]
    val_neg = neg_train[pair_count:pair_count + validation_count]
    lm_val_pos = pos_train[pair_count + validation_count:reserved]
    lm_val_neg = neg_train[pair_count + validation_count:reserved]
    sft_rows = pos_train[reserved:] + neg_train[reserved:]
    rng.shuffle(sft_rows)
    if sft_count is not None:
        if sft_count > len(sft_rows):
            raise ValueError("Requested SFT subset exceeds the remaining train reviews.")
        sft_rows = sft_rows[:sft_count]
    lm_val_rows = lm_val_pos + lm_val_neg
    rng.shuffle(lm_val_rows)

    def pack(rows):
        # One boundary token supplies context for the first real target. Windows
        # overlap by one token, so every corpus token after it is predicted once.
        stream = array("I", [tokenizer.eos_token])
        for _, _, text in rows:
            stream.extend(tokenizer.encode(text))
            stream.append(tokenizer.eos_token)
        return PackedReviews(torch.tensor(stream, dtype=torch.long), sft_tokens)

    def rank(positive, negative, prompts, count):
        if len(positive) < count or len(negative) < count:
            raise ValueError("The IMDb split has too few reviews for the requested preferences.")
        candidates = [_review_ids(row[2], tokenizer, completion_tokens)
                      for pair in zip(positive[:count], negative[:count]) for row in pair]
        scores = reward([tokenizer.decode(ids) for ids in candidates])
        examples = []
        for index in range(0, len(candidates), 2):
            # An exact tie provides no preference signal.
            if scores[index] == scores[index + 1]:
                continue
            winner, loser = (index, index + 1) if scores[index] > scores[index + 1] else (index + 1, index)
            examples.append((rng.choice(prompts), candidates[winner], candidates[loser]))
        if not examples:
            raise ValueError("The reward model returned no strict preferences.")
        return examples

    sft, lm_validation = pack(sft_rows), pack(lm_val_rows)
    subsets = {"sft": sft_rows, "lm_validation": lm_val_rows,
               "dpo": dpo_pos + dpo_neg, "dpo_validation": val_pos + val_neg}
    manifest = {
        "source_split": "train", "seed": seed,
        "removed_empty_or_duplicate_reviews": len(train) - len(unique),
        "review_ids": {name: [row[0] for row in rows] for name, rows in subsets.items()},
        "label_counts": {name: {str(label): sum(row[1] == label for row in rows)
                                for label in (0, 1)} for name, rows in subsets.items()},
        "sft_blocks": len(sft), "sft_targets": len(sft.tokens) - 1,
        "validation_blocks": len(lm_validation), "block_size": sft_tokens,
    }
    eval_rows = [row for pair in zip(lm_val_pos[:4], lm_val_neg[:4]) for row in pair]
    prompts = [tokenizer.decode(tokenizer.encode(row[2])[:8]) for row in eval_rows]
    manifest["generation_review_ids"] = [row[0] for row in eval_rows]
    return ReviewData(sft, lm_validation,
                      rank(dpo_pos, dpo_neg, TRAIN_PROMPTS, pair_count),
                      rank(val_pos, val_neg, EVAL_PROMPTS, validation_count),
                      prompts, manifest)

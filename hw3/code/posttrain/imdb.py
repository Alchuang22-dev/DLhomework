"""Provided IMDb training loops. The student objectives live in the notebook."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from .configs import get_configs
from .gpt import GPT
from .imdb_data import EVAL_PROMPTS, TRAIN_PROMPTS


@dataclass(frozen=True)
class Budget:
    sft_examples: int | None = 5_000
    sft_validation_reviews: int = 1_000
    dpo_pairs: int = 1_000
    validation_pairs: int = 64
    sft_batch: int = 8
    sft_microbatch: int = 4
    sft_warmup_ratio: float = 0.03
    sft_weight_decay: float = 0.01
    sft_eval_every: int = 100
    dpo_batch: int = 2
    dpo_steps: int = 250
    dpo_weight_decay: float = 0.01
    grpo_rollouts: int = 50
    prompts_per_rollout: int = 8
    group_size: int = 4
    updates_per_rollout: int = 2
    grpo_weight_decay: float = 0.01
    completion_tokens: int = 32
    sft_tokens: int = 512
    eval_samples_per_prompt: int = 2
    microbatch: int = 4
    seed: int = 42
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class TokenBatch:
    ids: torch.Tensor
    attention: torch.Tensor
    response: torch.Tensor

    def __getitem__(self, key):
        return TokenBatch(self.ids[key], self.attention[key], self.response[key])


def response_log_probs(model, batch):
    """Shift targets by one; leave only real response targets for the objective."""
    logits = model(batch.ids[:, :-1], batch.attention[:, :-1])
    targets = batch.ids[:, 1:].masked_fill(~batch.response, -100)
    return -F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")


def check_sft(sft_loss):
    """Check the masked loss and its gradient with unequal response lengths."""
    logs = torch.tensor([[-2.0, -4.0, -9.0], [-1.0, -9.0, -9.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    sft = sft_loss(logs, mask)
    torch.testing.assert_close(sft, torch.tensor(7 / 3))
    torch.testing.assert_close(torch.autograd.grad(sft, logs)[0], -mask.float() / 3)
    print("SFT check passed.")


def check_dpo(dpo_step):
    """Check a positive margin and a tie."""
    loss, accuracy = dpo_step(
        torch.tensor([[-2., -5.], [-3., -2.]]),
        torch.tensor([[-3., -4.], [-3., -2.]]), 0.5,
    )
    torch.testing.assert_close(loss, torch.tensor(0.5032044))
    torch.testing.assert_close(torch.as_tensor(accuracy), torch.tensor(0.5))
    print("DPO check passed.")


def check_grpo(compute_advantages, grpo_loss):
    """Check group normalization, clipping, padding and the reference KL term."""
    rewards = torch.tensor([[1., 3., 1., 3.], [2., 2., 2., 2.]])
    advantages = compute_advantages(rewards)
    torch.testing.assert_close(advantages, torch.tensor([[-1., 1., -1., 1.], [0., 0., 0., 0.]]),
                               atol=2e-5, rtol=0)

    current = torch.tensor([[1.4, 1.1], [0.7, 2.0]]).log().requires_grad_()
    old = torch.zeros_like(current)
    reference = current.detach().clone()
    completion_mask = torch.tensor([[True, True], [True, False]])
    loss = grpo_loss(current, old, reference, torch.tensor([1., -1.]), completion_mask, 0.2, 0.04)
    torch.testing.assert_close(loss, torch.tensor(-0.175))
    gradient = torch.autograd.grad(loss, current)[0]
    torch.testing.assert_close(gradient, torch.tensor([[0., -0.275], [0., 0.]]))
    loss = grpo_loss(current, old, reference + 1., torch.zeros(2), completion_mask, 0.2, 0.04)
    torch.testing.assert_close(loss, torch.tensor(0.02873127))
    print("GRPO checks passed.")


class ReviewExperiment:
    """Fine-tune all GPT-2 parameters; keep reward and reference models frozen."""

    def __init__(self, pretrained, directory, budget, device, reward):
        self.pretrained = Path(pretrained)
        self.directory = Path(directory)
        self.budget = budget
        self.device = device
        self.reward = reward
        self.rng = random.Random(budget.seed)
        torch.manual_seed(budget.seed)
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise FileExistsError(f"{self.directory} already has results. Set a new RUN_NAME.")
        self._write("budget", asdict(budget))
        self.policy = self._load_model()
        self.policy.requires_grad_(True)
        self.params = {name: param for name, param in self.policy.named_parameters()
                       if param.requires_grad}
        self.pretrained_params = {name: param.detach().cpu().clone()
                                  for name, param in self.params.items()}
        self.tokenizer = self.policy.tokenizer
        self.eval_prompts = EVAL_PROMPTS

    def configure_data(self, data):
        self.eval_prompts = data.eval_prompts
        self._write("data_manifest", data.manifest)
        self._write("evaluation_prompts", self.eval_prompts)

    def _load_model(self):
        return GPT.from_pretrained(get_configs(), self.pretrained).to(self.device).eval()

    def _write(self, name, value):
        (self.directory / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def _save(self, stage, log, start):
        torch.save({name: value.detach().cpu() for name, value in self.params.items()},
                   self.directory / f"{stage}.pt")
        (self.directory / f"{stage}_generated.json").unlink(missing_ok=True)
        (self.directory / "comparison.json").unlink(missing_ok=True)
        self._write(stage, {"seconds": perf_counter() - start, "history": log})
        return log

    def _restore(self, stage):
        state = self.pretrained_params if stage == "pretrained" else torch.load(
            self.directory / f"{stage}.pt", map_location="cpu", weights_only=True,
        )
        self.policy.load_state_dict(state, strict=True)

    def _reference(self):
        reference = self._load_model().requires_grad_(False)
        state = torch.load(self.directory / "sft.pt", map_location="cpu", weights_only=True)
        reference.load_state_dict(state, strict=True)
        return reference

    def _optimizer(self, lr, weight_decay):
        return torch.optim.AdamW(
            self.params.values(), lr=lr, weight_decay=weight_decay,
            betas=(self.budget.adam_beta1, self.budget.adam_beta2), eps=self.budget.adam_eps,
        )

    def _update(self, optimizer):
        torch.nn.utils.clip_grad_norm_(self.params.values(), self.budget.max_grad_norm,
                                       error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def _pack(self, examples):
        sequences, response_lengths = [], []
        for prompt, completion in examples:
            response = list(completion)
            sequences.append(self.tokenizer.encode(prompt) + response)
            response_lengths.append(len(response))
        width = max(map(len, sequences))
        if width > 128:
            raise ValueError("Packed prompt and response exceed the 128-token budget.")
        eos = self.tokenizer.eos_token
        ids, attention, mask = [], [], []
        for row, count in zip(sequences, response_lengths):
            n = len(row)
            ids.append(row + [eos] * (width - n))
            attention.append([True] * n + [False] * (width - n))
            mask.append([False] * (n - count - 1) + [True] * count + [False] * (width - n))
        return TokenBatch(torch.tensor(ids, device=self.device),
                          torch.tensor(attention, device=self.device),
                          torch.tensor(mask, device=self.device))

    @torch.no_grad()
    def _sample(self, prompts):
        """Return sampled continuations, old-policy token log-probs and decoded text."""
        rows = [self.tokenizer.encode(prompt) for prompt in prompts]
        width = max(map(len, rows))
        eos = self.tokenizer.eos_token
        if width + self.budget.completion_tokens > 128:
            raise ValueError("Rollout would exceed the 128-token budget.")
        ids = torch.tensor([[eos] * (width - len(row)) + row for row in rows], device=self.device)
        attention = torch.arange(width, device=self.device)[None, :] >= torch.tensor(
            [width - len(row) for row in rows], device=self.device)[:, None]
        active = torch.ones(ids.shape[0], dtype=torch.bool, device=self.device)
        cache = None
        tokens, masks, log_probs = [], [], []
        for _ in range(self.budget.completion_tokens):
            step_ids = ids if cache is None else tokens[-1]
            logits, cache = self.policy.cached_next_logits(step_ids, attention, cache)
            log_p = logits.float().log_softmax(-1)
            sample = torch.multinomial(log_p.exp(), 1).masked_fill(~active[:, None], eos)
            log_probs.append(log_p.gather(1, sample).masked_fill(~active[:, None], 0.))
            tokens.append(sample)
            masks.append(active[:, None])
            attention = torch.cat((attention, active[:, None]), dim=1)
            active = active & sample[:, 0].ne(eos)
            if not active.any():
                break
        completion = torch.cat(tokens, dim=1)
        completion_mask = torch.cat(masks, dim=1)
        batch = TokenBatch(torch.cat((ids, completion), dim=1), attention,
                           F.pad(completion_mask, (width - 1, 0), value=False))
        old = F.pad(torch.cat(log_probs, dim=1), (width - 1, 0))
        texts = [self.tokenizer.decode([t for t in row if t != eos]).strip()
                 for row in completion.tolist()]
        return batch, old, texts

    def _score(self, texts):
        return [score if text else 0. for text, score in zip(texts, self.reward(texts))]

    def _pack_lm(self, rows):
        width = max(len(row) for row in rows)
        if width - 1 > self.policy.cfg.block_size:
            raise ValueError("LM block exceeds the model context length.")
        ids = torch.full((len(rows), width), self.tokenizer.eos_token,
                         dtype=torch.long, device=self.device)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        for index, row in enumerate(rows):
            ids[index, :len(row)] = row.to(self.device)
            attention[index, :len(row)] = True
        return TokenBatch(ids, attention, attention[:, 1:])

    @torch.no_grad()
    def lm_validation_loss(self, examples):
        was_training = self.policy.training
        self.policy.eval()
        total, targets = 0., 0
        try:
            for start in range(0, len(examples), self.budget.sft_microbatch):
                batch = self._pack_lm([examples[i] for i in range(
                    start, min(start + self.budget.sft_microbatch, len(examples)))])
                total -= (response_log_probs(self.policy, batch) * batch.response).sum().item()
                targets += batch.response.sum().item()
        finally:
            self.policy.train(was_training)
        return total / targets

    def train_sft(self, examples, loss_function, lr, validation):
        """One epoch of packed causal LM, with token-weighted accumulation."""
        start = perf_counter()
        budget = self.budget
        if (not len(examples) or not len(validation) or lr <= 0 or
                min(budget.sft_batch, budget.sft_microbatch, budget.sft_eval_every) < 1 or
                not 0 <= budget.sft_warmup_ratio < 1):
            raise ValueError("Invalid SFT data or optimizer configuration.")
        self._restore("pretrained")
        self.policy.train()
        optimizer = self._optimizer(lr, budget.sft_weight_decay)
        optimizer.zero_grad(set_to_none=True)
        n_batches = math.ceil(len(examples) / budget.sft_batch)
        warmup = math.ceil(n_batches * budget.sft_warmup_ratio)
        order = list(range(len(examples)))
        random.Random(budget.seed).shuffle(order)
        log = [{"step": 0, "epoch": 0., "val_loss": self.lm_validation_loss(validation)}]
        self._write("sft_recipe", {
            "epochs": 1, "learning_rate": lr, "schedule": "linear warmup + cosine decay",
            "warmup_steps": warmup, "optimizer_steps": n_batches,
            "effective_batch": budget.sft_batch, "microbatch": budget.sft_microbatch,
            "weight_decay": budget.sft_weight_decay, "block_size": examples.block_size,
            "trainable_parameters": sum(p.numel() for p in self.params.values()),
        })
        print(f"SFT 0/{n_batches} | validation loss {log[0]['val_loss']:.3f}", flush=True)
        for step, offset in enumerate(range(0, len(order), budget.sft_batch), 1):
            if warmup and step <= warmup:
                factor = step / warmup
            else:
                progress = (step - warmup - 1) / max(1, n_batches - warmup)
                factor = 0.5 * (1. + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = lr * factor
            indices = order[offset:offset + budget.sft_batch]
            target_count = sum(len(examples[i]) - 1 for i in indices)
            total = 0.
            for begin in range(0, len(indices), budget.sft_microbatch):
                batch = self._pack_lm([examples[i] for i in indices[begin:begin + budget.sft_microbatch]])
                loss = loss_function(response_log_probs(self.policy, batch), batch.response)
                weighted = loss * (batch.response.sum() / target_count)
                weighted.backward()
                total += weighted.detach().item()
                del batch, loss, weighted
            self._update(optimizer)
            row = {"step": step, "epoch": min(offset + budget.sft_batch, len(order)) / len(order),
                   "loss": total, "lr": lr * factor, "targets": target_count}
            if step % budget.sft_eval_every == 0 or step == n_batches:
                row["val_loss"] = self.lm_validation_loss(validation)
            log.append(row)
            if step % 50 == 0 or "val_loss" in row:
                print(f"SFT {step}/{n_batches} | loss {total:.3f} | lr {lr * factor:.2e}" +
                      (f" | validation loss {row['val_loss']:.3f}" if "val_loss" in row else ""),
                      flush=True)
                self._write("sft_progress", {"history": log})
        self.policy.eval()
        return self._save("sft", log, start)

    def _dpo(self, reference, pairs, dpo_step, beta):
        flat = [(prompt, answer) for prompt, winner, loser in pairs for answer in (winner, loser)]
        batch = self._pack(flat)
        with torch.no_grad():
            ref = response_log_probs(reference, batch).sum(dim=-1).view(-1, 2)
        policy = response_log_probs(self.policy, batch).sum(dim=-1).view(-1, 2)
        return dpo_step(policy, ref, beta)

    def _validation(self, reference, pairs, dpo_step, beta):
        metrics = [0., 0.]
        with torch.no_grad():
            for start in range(0, len(pairs), self.budget.dpo_batch):
                rows = pairs[start:start + self.budget.dpo_batch]
                values = self._dpo(reference, rows, dpo_step, beta)
                for index, value in enumerate(values):
                    metrics[index] += float(value) * len(rows)
        return {"val_loss": metrics[0] / len(pairs), "val_accuracy": metrics[1] / len(pairs)}

    def train_dpo(self, pairs, validation, dpo_step, lr, beta):
        start = perf_counter()
        self._restore("sft")
        reference = self._reference()
        optimizer = self._optimizer(lr, self.budget.dpo_weight_decay)
        log = [{"step": 0, **self._validation(reference, validation, dpo_step, beta)}]
        n_batches = min(self.budget.dpo_steps,
                        (len(pairs) + self.budget.dpo_batch - 1) // self.budget.dpo_batch)
        for offset in range(0, n_batches * self.budget.dpo_batch, self.budget.dpo_batch):
            rows = pairs[offset:offset + self.budget.dpo_batch]
            loss, accuracy = self._dpo(reference, rows, dpo_step, beta)
            loss.backward()
            self._update(optimizer)
            step = len(log)
            row = {"step": step, "loss": float(loss.detach()), "accuracy": float(accuracy)}
            if step % max(1, n_batches // 4) == 0 or step == n_batches:
                row.update(self._validation(reference, validation, dpo_step, beta))
                print(f"DPO {step}/{n_batches} | validation accuracy {row['val_accuracy']:.3f}",
                      flush=True)
            log.append(row)
        return self._save("dpo", log, start)

    def train_grpo(self, compute_advantages, grpo_loss, lr, epsilon, kl_weight):
        start = perf_counter()
        self._restore("sft")
        reference = self._reference()
        torch.manual_seed(self.budget.seed)
        optimizer = self._optimizer(lr, self.budget.grpo_weight_decay)
        log = []
        group_size = self.budget.group_size
        size = self.budget.prompts_per_rollout * group_size
        slices = [slice(i, min(i + self.budget.microbatch, size))
                  for i in range(0, size, self.budget.microbatch)]
        for rollout in range(self.budget.grpo_rollouts):
            prompts = self.rng.choices(TRAIN_PROMPTS, k=self.budget.prompts_per_rollout)
            batch, old, texts = self._sample([p for p in prompts for _ in range(group_size)])
            rewards = torch.tensor(self._score(texts), device=self.device).view(-1, group_size)
            with torch.no_grad():
                advantages = compute_advantages(rewards).reshape(-1)
                ref = torch.cat([response_log_probs(reference, batch[s]) for s in slices])
            mean_reward = rewards.mean().item()
            for _ in range(self.budget.updates_per_rollout):
                total = 0.
                for part in slices:
                    current = response_log_probs(self.policy, batch[part])
                    loss = grpo_loss(current, old[part], ref[part], advantages[part],
                                     batch.response[part], epsilon, kl_weight)
                    weighted = loss * ((part.stop - part.start) / size)
                    weighted.backward()
                    total += weighted.detach().item()
                self._update(optimizer)
                log.append({"step": len(log) + 1, "rollout": rollout + 1,
                            "loss": total, "rollout_reward": mean_reward})
            if (rollout + 1) % 5 == 0 or rollout + 1 == self.budget.grpo_rollouts:
                print(f"GRPO {rollout + 1}/{self.budget.grpo_rollouts} | reward {mean_reward:.3f}",
                      flush=True)
        return self._save("grpo", log, start)

    def evaluate(self, stage):
        """Save samples and mean reward for one checkpoint on the held-out prompts."""
        self._restore(stage)
        prompts = [p for p in self.eval_prompts for _ in range(self.budget.eval_samples_per_prompt)]
        torch.manual_seed(self.budget.seed + 1)
        _, _, texts = self._sample(prompts)
        scores = self._score(texts)
        result = {
            "mean_reward": sum(scores) / len(scores),
            "samples": [dict(prompt=p, text=t, reward=r) for p, t, r in zip(prompts, texts, scores)],
        }
        self._write(f"{stage}_generated", result)
        return result

    def compare(self):
        """Compare stages scored with the same prompts and sampling seed."""
        results = {}
        for stage in ("sft", "dpo", "grpo"):
            path = self.directory / f"{stage}_generated.json"
            results[stage] = json.loads(path.read_text()) if path.is_file() else self.evaluate(stage)
        self._write("comparison", results)
        return results

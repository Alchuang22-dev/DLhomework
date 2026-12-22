"""Train the two language models and save metrics, generations and checkpoints."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from tokenizer.bpe import ByteBPETokenizer
from . import model
from notebook_utils import release_device_memory

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_batch(tokens, starts, length, device):
    """Each length+1 window supplies inputs and already shifted targets."""
    indices = np.asarray(starts)[:, None] + np.arange(length + 1)
    windows = torch.tensor(np.asarray(tokens[indices], dtype=np.int64), device=device)
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def evaluate(network, tokens, device, settings, batch_size, implementations):
    network.eval()
    length = settings["training"]["sequence_length"]
    windows = settings["evaluation"]["windows"]
    total, targets = 0.0, 0
    for start in range(0, windows, batch_size):
        positions = np.arange(start, min(start + batch_size, windows)) * length
        x, y = make_batch(tokens, positions, length, device)
        value = implementations.cross_entropy(network(x), y)
        total += float(value) * y.numel()
        targets += y.numel()
    ce = total / targets
    if not math.isfinite(ce):
        raise FloatingPointError("Validation loss is not finite.")
    return {"ce": ce, "perplexity": math.exp(ce) if ce < 709 else float("inf"),
            "targets": targets}


@torch.no_grad()
def generate(network, tokenizer, eos_id, device, settings):
    """Generate text with a full forward pass per token."""
    network.eval()
    cfg = settings["generation"]
    ids = tokenizer.encode(cfg["prompt"])
    if not ids:
        raise ValueError("The generation prompt must not be empty.")
    completion = []
    generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    length = settings["training"]["sequence_length"]
    for _ in range(cfg["max_new_tokens"]):
        inputs = torch.tensor([ids[-length:]], dtype=torch.long, device=device)
        probs = (network(inputs)[0, -1].float().cpu() / cfg["temperature"]).softmax(-1)
        sorted_probs, order = probs.sort(descending=True)
        sorted_probs[sorted_probs.cumsum(-1) - sorted_probs > cfg["top_p"]] = 0
        sorted_probs /= sorted_probs.sum()
        token = int(order[torch.multinomial(sorted_probs, 1, generator=generator)])
        if token == eos_id:
            break
        ids.append(token)
        completion.append(token)
    return {**cfg, "text": tokenizer.decode(ids, errors="replace"),
            "completion": tokenizer.decode(completion, errors="replace"),
            "completion_ids": completion, "eos_id": eos_id}


def learning_rate(step, settings):
    cfg = settings["training"]["learning_rate"]
    warmup = cfg["warmup_steps"]
    if step <= warmup:
        return cfg["peak"] * step / warmup
    progress = (step - warmup) / (cfg["schedule_steps"] - warmup)
    return cfg["final"] + 0.5 * (cfg["peak"] - cfg["final"]) * (1 + math.cos(math.pi * progress))


def make_optimizer(network, settings):
    cfg = settings["training"]["optimizer"]
    return torch.optim.AdamW([
        {"params": [p for p in network.parameters() if p.ndim >= 2],
         "weight_decay": cfg["weight_decay_matrices"]},
        {"params": [p for p in network.parameters() if p.ndim < 2],
         "weight_decay": cfg["weight_decay_other"]},
    ], lr=settings["training"]["learning_rate"]["peak"], betas=tuple(cfg["betas"]), eps=cfg["eps"])


def train_model(mixer, args, settings, data, valid, starts, tokenizer, data_hashes, implementations):
    cfg = settings["training"]
    steps, batch, length = cfg["steps"], cfg["batch_size"], cfg["sequence_length"]
    out = args.out / mixer
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; choose a new RUN_NAME or use the view-results cell.")

    torch.manual_seed(cfg["seed"])
    network = model.LanguageModel(model.ModelConfig(**settings["model"]), mixer=mixer, implementations=implementations)
    parameters = sum(p.numel() for p in network.parameters())
    if parameters != settings["expected_parameters_per_model"]:
        raise ValueError("Model parameter count differs from the configuration.")
    optimizer = None
    try:
        network.to(args.device)
        optimizer = make_optimizer(network, settings)
        # Report unfinished components before creating output files.
        with torch.no_grad():
            x, y = make_batch(valid, [0], min(2, length), args.device)
            implementations.cross_entropy(network(x), y)
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "config.json", {
            "model": mixer, "settings": settings, "parameters": parameters,
            "microbatch_size": args.microbatch, "device": str(args.device),
            "data_sha256": data_hashes,
        })

        initial = evaluate(network, valid, args.device, settings, args.eval_batch, implementations)
        validation = [{"step": 0, **initial}]
        save_json(out / "validation.json", validation)
        if mixer == "transformer":
            before = generate(network, tokenizer, settings["tokenizer"]["eos_id"], args.device, settings)
            save_json(out / "generation_before.json", before)
        label = {"transformer": "Transformer", "linear": "Recurrent linear attention"}[mixer]
        with (
            (out / "training.jsonl").open("w", encoding="utf-8") as log,
            tqdm(total=steps, desc=label, unit="step") as progress,
        ):
            progress.set_postfix_str(f"val CE {initial['ce']:.4f}, PPL {initial['perplexity']:.2f}")
            metrics = initial
            for step in range(1, steps + 1):
                network.train()
                rate = learning_rate(step, settings)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                optimizer.zero_grad(set_to_none=True)
                value = 0.0
                positions = starts[(step - 1) * batch:step * batch]
                for offset in range(0, batch, args.microbatch):
                    selected = positions[offset:offset + args.microbatch]
                    x, y = make_batch(data, selected, length, args.device)
                    part = implementations.cross_entropy(network(x), y) * (len(selected) / batch)
                    part.backward()
                    value += float(part.detach())
                norm = torch.nn.utils.clip_grad_norm_(network.parameters(), cfg["optimizer"]["gradient_clip_norm"])
                if not math.isfinite(value) or not bool(torch.isfinite(norm)):
                    raise FloatingPointError(f"Nonfinite loss or gradient at {mixer} step {step}.")
                optimizer.step()
                log.write(json.dumps({"step": step, "loss": value, "lr": rate}) + "\n")
                log_step = step % cfg["log_every"] == 0 or step == steps
                eval_step = step % settings["evaluation"]["every_steps"] == 0 or step == steps
                if log_step or eval_step:
                    log.flush()
                if eval_step:
                    metrics = evaluate(network, valid, args.device, settings, args.eval_batch, implementations)
                    validation.append({"step": step, **metrics})
                    save_json(out / "validation.json", validation)
                if log_step or eval_step:
                    progress.set_postfix_str(
                        f"train CE {value:.4f}, val CE {metrics['ce']:.4f}, "
                        f"PPL {metrics['perplexity']:.2f}, lr {rate:.2e}",
                        refresh=False,
                    )
                progress.update()

        if mixer == "transformer":
            after = generate(network, tokenizer, settings["tokenizer"]["eos_id"], args.device, settings)
            save_json(out / "generation_after.json", after)
        save_checkpoint(out / "final.pt", {
            "model": network.state_dict(), "model_config": settings["model"],
            "mixer": mixer, "step": steps, "eos_id": settings["tokenizer"]["eos_id"],
        })
        save_json(out / "metrics.json", {"model": mixer, "initial": initial, "final": validation[-1]})
        print(f"{mixer}: completed {steps} updates. Results: {out}", flush=True)

    finally:
        network = optimizer = None
        release_device_memory()


def validate_settings(settings):
    train, evaluation = settings["training"], settings["evaluation"]
    for value in (train["steps"], train["batch_size"], train["sequence_length"], train["log_every"],
                  evaluation["windows"], evaluation["every_steps"], evaluation.get("batch_size", 8)):
        if not isinstance(value, int) or value < 1:
            raise ValueError("Training sizes and logging intervals must be positive integers.")
    microbatch = train.get("microbatch_size", train["batch_size"])
    if not isinstance(microbatch, int) or not 1 <= microbatch <= train["batch_size"]:
        raise ValueError("Configured microbatch size must be a positive integer no larger than the effective batch.")
    schedule = train["learning_rate"]
    if not 0 <= schedule["warmup_steps"] < schedule["schedule_steps"] == train["steps"]:
        raise ValueError("The learning-rate schedule must cover all configured updates.")
    if train["sequence_length"] > settings["model"]["max_seq_len"]:
        raise ValueError("Training sequence length exceeds the model context.")
    if train["dtype"] != "float32":
        raise ValueError("This assignment uses float32 training.")
    if train["targets_per_model"] != train["steps"] * train["batch_size"] * train["sequence_length"]:
        raise ValueError("Configured target count does not match the training dimensions.")
    if evaluation["targets"] != evaluation["windows"] * train["sequence_length"]:
        raise ValueError("Configured validation target count is inconsistent.")
    generation = settings["generation"]
    if generation["temperature"] <= 0 or not 0 < generation["top_p"] <= 1 or generation["max_new_tokens"] < 1:
        raise ValueError("Invalid generation settings.")


def run_pretraining(config, implementations, *, data_dir=None, out_dir=None, models=("transformer", "linear"), device="auto", microbatch=None, threads=4):
    """Check implementations, train selected models and save experiment results.
    
    Parameters
    ----------
    config : dict or str or pathlib.Path
        Configuration dictionary or path to its JSON file. It specifies the
        model, tokenizer, training budget, validation and generation settings.
    implementations : PretrainImplementations
        Current six student functions used by the models and loss computation.
    data_dir : str or pathlib.Path or None, optional
        Directory produced by prepare_data. None uses data/pretraining.
    out_dir : str or pathlib.Path or None, optional
        Run directory. None uses outputs/part_two. Each selected model gets
        its own subdirectory, which must be absent or empty.
    models : sequence of {"transformer", "linear"}, optional
        Models to train in order. Default trains both; pass a one-element
        tuple to train one model.
    device : {"auto", "cpu", "mps", "cuda"}, optional
        Training backend. "auto" selects CUDA, then MPS, then CPU.
        Default is "auto".
    microbatch : int or None, optional
        Examples per forward/backward pass, accumulated to the effective
        batch size. None uses the configuration's microbatch_size, or its
        batch_size if unset. Must be positive and no larger than batch_size.
    threads : int, optional
        Positive number of PyTorch CPU threads. Default is 4.
    
    Returns
    -------
    run_dir : pathlib.Path
        Directory containing each model's logs, metrics and final checkpoint.
    
    Notes
    -----
    Checks the selected models' components before training and creates fresh
    models and optimizers. Transformer-only runs require the first five
    functions. Linear-model runs also verify the recurrent function.
    Existing model results are not overwritten. An interrupted run retains
    written logs but cannot be resumed.
    """
    from copy import deepcopy
    from types import SimpleNamespace
    from .check import check_components
    from notebook_utils import select_device
    selected_models = list(models)
    if not selected_models or any(name not in ("transformer", "linear") for name in selected_models):
        raise ValueError("Choose transformer and/or linear.")
    check_components(implementations, transformer_only="linear" not in selected_models, verbose=False)
    args = SimpleNamespace(config=config, data_dir=Path(data_dir) if data_dir else ROOT / "data/pretraining",
                           out=Path(out_dir) if out_dir else ROOT / "outputs/part_two", models=selected_models,
                           device=str(select_device(device)), microbatch=microbatch, threads=threads)
    settings = deepcopy(config) if isinstance(config, dict) else json.loads(Path(config).read_text())
    validate_settings(settings)
    batch = settings["training"]["batch_size"]
    args.microbatch = (args.microbatch if args.microbatch is not None
                       else settings["training"].get("microbatch_size", batch))
    args.eval_batch = min(settings["evaluation"].get("batch_size", 8), args.microbatch)
    if not 1 <= args.microbatch <= batch or args.threads < 1:
        raise ValueError("Use a positive thread count and a microbatch no larger than the effective batch.")
    args.device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    names = ("train_tokens.npy", "valid_tokens.npy", "reference_tokenizer.json", "manifest.json")
    if any(not (args.data_dir / name).is_file() for name in names):
        raise ValueError("Prepared data is missing; run the data-preparation cell first.")
    data_hashes = {name: file_hash(args.data_dir / name) for name in names[:3]}
    data = np.load(args.data_dir / "train_tokens.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(args.data_dir / "valid_tokens.npy", mmap_mode="r", allow_pickle=False)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    for split, tokens in (("train", data), ("valid", valid)):
        record = manifest["splits"][split]
        if (record["sha256"] != data_hashes[f"{split}_tokens.npy"]
                or record["tokens"] != tokens.size):
            raise ValueError(f"The prepared {split} data does not match its manifest; prepare the data in a new directory.")
    if manifest["tokenizer"]["sha256"] != data_hashes["reference_tokenizer.json"]:
        raise ValueError("The reference tokenizer does not match its data manifest.")
    tokenizer = ByteBPETokenizer.load(args.data_dir / "reference_tokenizer.json")
    metadata = json.loads((args.data_dir / "reference_tokenizer.json").read_text())["metadata"]
    spec = settings["tokenizer"]
    if (len(tokenizer.vocab) != spec["base_bpe_vocab_size"] or metadata["eos_id"] != spec["eos_id"]
            or metadata["total_vocab_size"] != settings["model"]["vocab_size"]
            or spec["eos_id"] != len(tokenizer.vocab)
            or settings["model"]["vocab_size"] != len(tokenizer.vocab) + 1):
        raise ValueError("The reference tokenizer does not match the model configuration.")
    for tokens in (data, valid):
        if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer) or tokens.size == 0:
            raise ValueError("Prepared token arrays must be nonempty one-dimensional integer arrays.")
        if int(tokens.min()) < 0 or int(tokens.max()) >= settings["model"]["vocab_size"]:
            raise ValueError("Prepared data contains an out-of-vocabulary token.")
    length = settings["training"]["sequence_length"]
    if len(data) < settings["training"]["targets_per_model"] + 1 or len(valid) < settings["evaluation"]["targets"] + 1:
        raise ValueError("Prepared data does not contain enough complete training or validation windows.")
    starts = np.arange((len(data) - 1) // length, dtype=np.int64) * length
    np.random.default_rng(settings["training"]["seed"]).shuffle(starts)
    starts = starts[:settings["training"]["steps"] * batch]
    for mixer in dict.fromkeys(args.models):
        train_model(mixer, args, settings, data, valid, starts, tokenizer, data_hashes, implementations)
    return args.out

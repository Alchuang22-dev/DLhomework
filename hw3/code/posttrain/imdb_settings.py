"""Map the grouped Part Three configuration to the training budget."""

from .imdb import Budget


# Configuration key: (Budget field, description shown in the notebook).
FIELDS = {
    "common": {
        "seed": ("seed", "Random seed for data splits and training"),
        "adam_beta1": ("adam_beta1", "AdamW first-moment coefficient"),
        "adam_beta2": ("adam_beta2", "AdamW second-moment coefficient"),
        "adam_eps": ("adam_eps", "AdamW numerical-stability epsilon"),
        "max_grad_norm": ("max_grad_norm", "Gradient-norm clipping threshold"),
    },
    "sft": {
        "reviews": ("sft_examples", "Training reviews; null uses all remaining train reviews"),
        "validation_reviews": ("sft_validation_reviews", "Held-out reviews for LM validation"),
        "sequence_length": ("sft_tokens", "Next-token targets per packed LM block"),
        "batch_size": ("sft_batch", "LM blocks per optimizer update, after accumulation"),
        "microbatch_size": ("sft_microbatch", "LM blocks per forward/backward pass"),
        "learning_rate": (None, "Peak learning rate; linear warmup then cosine decay"),
        "warmup_ratio": ("sft_warmup_ratio", "Fraction of optimizer updates used for warmup"),
        "weight_decay": ("sft_weight_decay", "AdamW weight decay"),
        "eval_every": ("sft_eval_every", "Validate every N updates, also before and after training"),
    },
    "dpo": {
        "pairs": ("dpo_pairs", "Requested preference pairs; exact reward ties are discarded"),
        "validation_pairs": ("validation_pairs", "Requested held-out preference pairs"),
        "batch_size": ("dpo_batch", "Preference pairs per update; two sequences per pair"),
        "max_steps": ("dpo_steps", "Maximum optimizer updates; at most one pass over pairs"),
        "learning_rate": (None, "Constant DPO learning rate"),
        "beta": (None, "Scale of the reference-adjusted preference log-ratio"),
        "weight_decay": ("dpo_weight_decay", "AdamW weight decay"),
    },
    "grpo": {
        "rollouts": ("grpo_rollouts", "Number of fresh sampling rounds"),
        "prompts_per_rollout": ("prompts_per_rollout", "Prompt draws per round"),
        "group_size": ("group_size", "Candidate completions per prompt"),
        "updates_per_rollout": ("updates_per_rollout", "Optimizer updates reusing one sampled batch"),
        "microbatch_size": ("microbatch", "Completions per gradient microbatch; sampling is not split"),
        "learning_rate": (None, "Constant GRPO learning rate"),
        "clip_epsilon": (None, "Probability-ratio clipping radius"),
        "kl_weight": (None, "Coefficient of the KL penalty to the frozen SFT reference"),
        "weight_decay": ("grpo_weight_decay", "AdamW weight decay"),
    },
    "evaluation": {
        "completion_tokens": ("completion_tokens", "Maximum generated tokens; also DPO excerpt length"),
        "samples_per_prompt": ("eval_samples_per_prompt", "Samples per held-out prompt; eight fixed prompts"),
    },
}


def make_budget(config):
    """Require every documented setting and map it without hidden overrides."""
    if set(config) != set(FIELDS):
        raise ValueError(f"Configuration sections must be {list(FIELDS)}")
    values = {}
    for section, fields in FIELDS.items():
        if set(config[section]) != set(fields):
            raise ValueError(f"Settings in {section} must be {list(fields)}")
        for key, (target, _) in fields.items():
            if target is not None:
                values[target] = config[section][key]
    return Budget(**values)

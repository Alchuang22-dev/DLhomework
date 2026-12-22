"""GPT-2 settings for SFT and DPO."""

from dataclasses import asdict, dataclass


@dataclass
class TrainingConfig:
    n_layers: int = 12
    n_heads: int = 12
    embedding_dim: int = 768
    dropout_rate: float = 0.0
    use_bias: bool = True
    block_size: int = 1024
    vocab_size: int = 50257
    grad_clip: float = 1.0
    batch_size: int = 1
    lr: float = 1e-6
    num_steps: int = 200000
    num_epochs: int = 1
    kl_beta: float = 0.1
    out_dir: str = ""
    log_every: int = 100
    eval_every: int = 5000

    def dict(self):
        return asdict(self)


def get_configs(name="gpt2"):
    """Create a GPT-2 training configuration.
    
    Parameters
    ----------
    name : {"gpt2", "gpt2/dropout"}, optional
        "gpt2" disables dropout; "gpt2/dropout" uses dropout rate 0.2 for SFT.
        Default is "gpt2".
    
    Returns
    -------
    config : TrainingConfig
        New configuration object. Set its training fields in the notebook.
    """
    if name not in ("gpt2", "gpt2/dropout"):
        raise ValueError(f"Unknown model configuration: {name}")
    return TrainingConfig(dropout_rate=0.2 if name.endswith("/dropout") else 0.0)

"""Model, tokenizer, and training configuration for PhoneControlLM."""

from __future__ import annotations

from dataclasses import dataclass

SPECIAL_TOKENS: list[str] = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<ACT>",
    "<GOAL>",
    "<APP>",
    "<HIST>",
    "<UI>",
    "<OPEN>",
    "<TAP>",
    "<TYPE>",
    "<SCROLL>",
    "<BACK>",
    "<HOME>",
    "<ENTER>",
    "<WAIT>",
    "<DONE>",
    "<SEP>",
]

SPECIAL_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}

PAD_ID = SPECIAL_TOKEN_TO_ID["<PAD>"]
BOS_ID = SPECIAL_TOKEN_TO_ID["<BOS>"]
EOS_ID = SPECIAL_TOKEN_TO_ID["<EOS>"]
ACT_ID = SPECIAL_TOKEN_TO_ID["<ACT>"]

APP_NAMES: list[str] = [
    "home",
    "settings",
    "whatsapp",
    "clock",
    "calculator",
    "notes",
    "youtube",
    "browser",
    "music",
    "contacts",
]

VALID_ACTION_KINDS: tuple[str, ...] = (
    "OPEN",
    "TAP",
    "TYPE",
    "SCROLL",
    "BACK",
    "HOME",
    "ENTER",
    "WAIT",
    "DONE",
)

VALID_SCROLL_DIRECTIONS: tuple[str, ...] = ("up", "down", "left", "right")


@dataclass
class ModelConfig:
    """Architecture config yielding exactly 1,003,136 unique parameters."""

    vocab_size: int = 1152
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 200
    max_seq_len: int = 256
    dropout: float = 0.05
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    act_id: int = ACT_ID

    # Exact unique params: 1152*128 + 6*(4*128*128 + 3*128*200 + 2*128) + 128 = 1,003,136
    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        dim = self.d_model // self.n_heads
        if dim % 2 != 0:
            raise ValueError(f"head_dim ({dim}) must be even for RoPE")
        return dim


@dataclass
class TrainConfig:
    """Training hyperparameters for the 1,000,000-token corpus budget."""

    target_tokens: int = 1_000_000
    val_tokens: int = 80_000
    test_tokens: int = 80_000
    batch_size: int = 32
    epochs: int = 8
    lr: float = 3e-3
    min_lr: float = 1e-4
    warmup_ratio: float = 0.08
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    loss_mode: str = "weighted"
    obs_loss_weight: float = 0.15
    dropout: float = 0.05
    seed: int = 42
    eval_every: int = 400
    num_threads: int = 4

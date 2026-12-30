"""PhoneControlGPT: 1.00M-parameter decoder-only Transformer (RoPE + RMSNorm + SwiGLU + SDPA)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """FP32-safe Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-split RoPE to query and key tensors of shape (B, H, T, D)."""
    cos_b = cos.to(dtype=q.dtype, device=q.device).unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin_b = sin.to(dtype=q.dtype, device=q.device).unsqueeze(0).unsqueeze(0)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        out1 = x1 * cos_b - x2 * sin_b
        out2 = x2 * cos_b + x1 * sin_b
        return torch.cat((out1, out2), dim=-1)

    return _rotate(q), _rotate(k)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA with safe KV-cache handling."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        bsz, q_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            past_len = past_k.shape[2]
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        else:
            past_len = 0

        new_cache: KVCache | None = (k, v) if (use_cache or kv_cache is not None) else None
        drop_p = self.dropout if self.training else 0.0

        # Critical SDPA safety:
        # When q_len == 1 and past_len > 0, is_causal=True masks out cached history!
        if past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
        elif q_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False)
        else:
            k_len = k.shape[2]
            q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # True = attend
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, d_model)
        return self.o_proj(attn_out), new_cache


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attn_out, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class PhoneControlGPT(nn.Module):
    """Compact ~1.00M-parameter causal language model for phone UI control."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        c = self.config

        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
        self.norm = RMSNorm(c.d_model, eps=c.norm_eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)

        if c.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(c.head_dim, c.max_seq_len, theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = residual_std if (name.endswith("o_proj") or name.endswith("w_down")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> dict[str, int]:
        """Count unique trainable and total parameters (deduplicating tied weights)."""
        seen: set[int] = set()
        total = 0
        trainable = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n

        emb_params = self.tok_emb.weight.numel()
        norm_params = sum(
            m.weight.numel() for m in self.modules() if isinstance(m, RMSNorm)
        )
        non_emb = total - emb_params
        return {
            "total": total,
            "trainable": trainable,
            "embedding": emb_params,
            "non_embedding": non_emb,
            "norms": norm_params,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        bsz, seq_len = input_ids.shape
        end_pos = start_pos + seq_len
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence end position {end_pos} exceeds max_seq_len {self.config.max_seq_len}"
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = self.tok_emb(input_ids)
        want_cache = use_cache or (kv_caches is not None)
        new_caches: list[KVCache] | None = [] if want_cache else None

        for idx, layer in enumerate(self.layers):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, next_cache = layer(x, cos, sin, kv_cache=layer_cache, use_cache=want_cache)
            if new_caches is not None and next_cache is not None:
                new_caches.append(next_cache)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss, new_caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_id: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively generate action tokens (returns generated tokens only)."""
        was_training = self.training
        self.eval()
        try:
            stop_id = self.config.eos_id if eos_id is None else eos_id
            bsz, prompt_len = input_ids.shape
            if prompt_len > self.config.max_seq_len:
                input_ids = input_ids[:, -self.config.max_seq_len :]
                prompt_len = input_ids.shape[1]

            def _sample(step_logits: torch.Tensor) -> torch.Tensor:
                if temperature <= 0.0:
                    return torch.argmax(step_logits, dim=-1, keepdim=True)
                scaled = step_logits / temperature
                if top_k > 0 and top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    cutoff = vals[:, -1].unsqueeze(-1)
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                return torch.multinomial(probs, num_samples=1)

            remaining_ctx = self.config.max_seq_len - prompt_len
            steps = min(max_new_tokens, remaining_ctx)
            if steps <= 0:
                return torch.empty((bsz, 0), dtype=input_ids.dtype, device=input_ids.device)

            generated: list[torch.Tensor] = []
            finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)

            if use_cache:
                logits, _, kv_caches = self.forward(input_ids, start_pos=0, use_cache=True)
                next_tok = _sample(logits[:, -1, :])
                generated.append(next_tok)
                finished = finished | (next_tok.squeeze(-1) == stop_id)
                cur_pos = prompt_len

                for _ in range(steps - 1):
                    if bool(finished.all()):
                        break
                    logits, _, kv_caches = self.forward(
                        next_tok, kv_caches=kv_caches, start_pos=cur_pos, use_cache=True
                    )
                    next_tok = _sample(logits[:, -1, :])
                    next_tok = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_tok, self.config.pad_id),
                        next_tok,
                    )
                    generated.append(next_tok)
                    finished = finished | (next_tok.squeeze(-1) == stop_id)
                    cur_pos += 1
            else:
                seq = input_ids
                for _ in range(steps):
                    if bool(finished.all()):
                        break
                    logits, _, _ = self.forward(seq, start_pos=0, use_cache=False)
                    next_tok = _sample(logits[:, -1, :])
                    next_tok = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_tok, self.config.pad_id),
                        next_tok,
                    )
                    generated.append(next_tok)
                    finished = finished | (next_tok.squeeze(-1) == stop_id)
                    seq = torch.cat((seq, next_tok), dim=1)

            return torch.cat(generated, dim=1)
        finally:
            if was_training:
                self.train()

"""Training pipeline for PhoneControlGPT (~1.00M params, 1M-token corpus budget)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .actions import action_equal, parse_action
from .config import ModelConfig, TrainConfig
from .dataset import ActionSFTDataset, collate_action_batch, default_model_config_for_tokenizer
from .model import PhoneControlGPT
from .tokenizer import ByteBPETokenizer


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    return torch.device(device_arg)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def _build_optimizer(model: PhoneControlGPT, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


@torch.no_grad()
def evaluate_validation(
    model: PhoneControlGPT,
    tok: ByteBPETokenizer,
    val_ds: ActionSFTDataset,
    *,
    device: torch.device,
    batch_size: int = 32,
    loss_mode: str = "action_only",
    max_seq_len: int = 256,
    max_gen_samples: int = 200,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_action_batch(b, pad_id=tok.pad_id, loss_mode="action_only", max_seq_len=max_seq_len),
    )

    total_loss_sum = 0.0
    total_sup_tokens = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        sup_n = int((y != -100).sum().item())
        if sup_n == 0:
            continue
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss, _ = model(x, targets=y)
        if loss is not None:
            total_loss_sum += float(loss.item()) * sup_n
            total_sup_tokens += sup_n

    val_loss = total_loss_sum / max(1, total_sup_tokens)

    # Greedy exact action match on a deterministic subset of validation steps
    n_gen = min(max_gen_samples, len(val_ds))
    exact = 0
    if n_gen > 0:
        stride = max(1, len(val_ds) // n_gen)
        indices = list(range(0, len(val_ds), stride))[:n_gen]
        for idx in indices:
            ids, act_pos = val_ds.samples[idx]
            gold_raw = val_ds.meta[idx]["action"]
            gold = parse_action(gold_raw)
            prompt = torch.tensor([ids[: act_pos + 1]], dtype=torch.long, device=device)
            gen_ids = model.generate(prompt, max_new_tokens=36, eos_id=tok.eos_id, temperature=0.0, use_cache=True)
            pred_raw = tok.decode(gen_ids[0].tolist(), skip_special_tokens=False)
            pred = parse_action(pred_raw)
            if action_equal(pred, gold):
                exact += 1

    model.train()
    return {
        "val_loss": round(val_loss, 5),
        "val_exact_action_acc": round(exact / max(1, n_gen), 5),
        "val_gen_samples": n_gen,
    }


def save_checkpoint(
    path: str | Path,
    model: PhoneControlGPT,
    model_cfg: ModelConfig,
    train_cfg: dict[str, Any],
    tok: ByteBPETokenizer,
    metrics: dict[str, Any],
) -> None:
    """Save a PyTorch `weights_only=True` safe checkpoint containing only tensors & plain dicts."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "model_state_dict": cpu_state,
        "model_config": asdict(model_cfg),
        "train_config": train_cfg,
        "tokenizer": tok.to_dict(),
        "metrics": metrics,
    }
    torch.save(payload, out_path)


def train_model(
    *,
    data_dir: str | Path,
    out_dir: str | Path,
    epochs: int = 16,
    batch_size: int = 32,
    lr: float = 3e-3,
    min_lr: float = 1e-4,
    warmup_ratio: float = 0.08,
    weight_decay: float = 0.03,
    grad_clip: float = 1.0,
    loss_mode: str = "weighted",
    obs_loss_weight: float = 0.10,
    dropout: float = 0.0,
    device_arg: str = "auto",
    amp_arg: str = "auto",
    num_threads: int = 4,
    eval_every: int = 800,
    max_steps: int = 0,
    seed: int = 42,
    max_gen_val: int = 200,
    init_from: str | Path | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    device = resolve_device(device_arg)
    if device.type == "cpu":
        torch.set_num_threads(max(1, num_threads))

    amp_dtype: torch.dtype | None = None
    if amp_arg == "bf16":
        amp_dtype = torch.bfloat16
    elif amp_arg == "fp16":
        amp_dtype = torch.float16
    elif amp_arg == "auto" and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None

    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok = ByteBPETokenizer.load(data_path / "tokenizer.json")
    model_cfg = default_model_config_for_tokenizer(tok, dropout=dropout)
    model = PhoneControlGPT(model_cfg).to(device)
    if init_from is not None:
        init_payload = torch.load(Path(init_from), map_location=device, weights_only=True)
        model.load_state_dict(init_payload["model_state_dict"])
        print(f"[train] Initialized weights from {init_from}")
    param_counts = model.count_parameters()

    train_ds = ActionSFTDataset(data_path / "train.jsonl", max_seq_len=model_cfg.max_seq_len)
    val_ds = ActionSFTDataset(data_path / "val.jsonl", max_seq_len=model_cfg.max_seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"Empty training dataset at {data_path / 'train.jsonl'}")

    use_weighted = loss_mode == "weighted"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=lambda b: collate_action_batch(
            b,
            pad_id=tok.pad_id,
            loss_mode=loss_mode,
            max_seq_len=model_cfg.max_seq_len,
            return_obs_targets=use_weighted,
        ),
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    optimizer = _build_optimizer(model, lr=lr, weight_decay=weight_decay)

    train_cfg_dict: dict[str, Any] = {
        "data_dir": str(data_path),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "min_lr": min_lr,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "loss_mode": loss_mode,
        "obs_loss_weight": obs_loss_weight,
        "dropout": dropout,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "none",
        "num_threads": num_threads,
        "eval_every": eval_every,
        "max_steps": max_steps,
        "seed": seed,
        "init_from": str(init_from) if init_from is not None else None,
    }

    print(
        f"[train] device={device} amp={train_cfg_dict['amp_dtype']} loss={loss_mode} "
        f"(obs_w={obs_loss_weight}) dropout={dropout} params={param_counts['total']:,} "
        f"train_samples={len(train_ds):,} val_samples={len(val_ds):,} "
        f"total_steps={total_steps} lr={lr} wd={weight_decay}"
    )

    ckpt_path = out_path / "phone_control_1m.pt"
    history: list[dict[str, Any]] = []
    best_score = (-1.0, float("-inf"))  # (val_exact_action_acc, -val_loss)
    best_metrics: dict[str, Any] = {}

    global_step = 0
    total_tokens_seen = 0
    action_tokens_seen = 0
    running_loss = 0.0
    running_batches = 0
    t_start = time.perf_counter()

    model.train()
    for epoch in range(1, epochs + 1):
        for batch_tensors in train_loader:
            if global_step >= total_steps:
                break
            cur_lr = _compute_lr(global_step, total_steps, warmup_steps, lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if use_weighted:
                x, y_act, y_obs = batch_tensors
                non_pad_n = int((x != tok.pad_id).sum().item())
                act_n = int((y_act != -100).sum().item())
                x = x.to(device)
                y_act = y_act.to(device)
                y_obs = y_obs.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits, _, _ = model(x)
                    vsize = logits.shape[-1]
                    act_loss = F.cross_entropy(logits.reshape(-1, vsize), y_act.reshape(-1), ignore_index=-100)
                    obs_loss = F.cross_entropy(logits.reshape(-1, vsize), y_obs.reshape(-1), ignore_index=-100)
                    loss = act_loss + obs_loss_weight * obs_loss
            else:
                x, y = batch_tensors
                non_pad_n = int((x != tok.pad_id).sum().item())
                act_n = int((y != -100).sum().item())
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, loss, _ = model(x, targets=y)
                assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            global_step += 1
            total_tokens_seen += non_pad_n
            action_tokens_seen += act_n
            running_loss += float(loss.item())
            running_batches += 1

            should_eval = (
                global_step == total_steps
                or (eval_every > 0 and global_step % eval_every == 0)
            )
            if should_eval:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t_start
                tok_per_s = total_tokens_seen / max(1e-6, elapsed)
                avg_train_loss = running_loss / max(1, running_batches)
                running_loss = 0.0
                running_batches = 0

                val_metrics = evaluate_validation(
                    model,
                    tok,
                    val_ds,
                    device=device,
                    batch_size=max(batch_size, 32),
                    loss_mode=loss_mode,
                    max_seq_len=model_cfg.max_seq_len,
                    max_gen_samples=max_gen_val,
                    amp_dtype=amp_dtype,
                )
                entry = {
                    "epoch": epoch,
                    "step": global_step,
                    "lr": round(cur_lr, 6),
                    "train_loss": round(avg_train_loss, 5),
                    "tokens_seen": total_tokens_seen,
                    "action_tokens_seen": action_tokens_seen,
                    "tok_per_s": round(tok_per_s, 1),
                    "elapsed_s": round(elapsed, 2),
                    **val_metrics,
                }
                history.append(entry)
                print(
                    f"[step {global_step:4d}/{total_steps}] ep={epoch} "
                    f"loss={entry['train_loss']:.4f} val_loss={entry['val_loss']:.4f} "
                    f"val_acc={entry['val_exact_action_acc']*100:.1f}% "
                    f"tok={total_tokens_seen:,} ({tok_per_s:,.0f} tok/s) lr={cur_lr:.5f}"
                )

                score = (val_metrics["val_exact_action_acc"], -val_metrics["val_loss"])
                if score > best_score:
                    best_score = score
                    best_metrics = dict(entry)
                    save_checkpoint(ckpt_path, model, model_cfg, train_cfg_dict, tok, best_metrics)

        if global_step >= total_steps:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - t_start

    if not ckpt_path.exists():
        best_metrics = {
            "epoch": epochs,
            "step": global_step,
            "tokens_seen": total_tokens_seen,
            "action_tokens_seen": action_tokens_seen,
            "tok_per_s": round(total_tokens_seen / max(1e-6, total_elapsed), 1),
            "elapsed_s": round(total_elapsed, 2),
        }
        save_checkpoint(ckpt_path, model, model_cfg, train_cfg_dict, tok, best_metrics)

    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "param_counts": param_counts,
        "train_config": train_cfg_dict,
        "total_tokens_seen": total_tokens_seen,
        "action_tokens_seen": action_tokens_seen,
        "total_elapsed_s": round(total_elapsed, 2),
        "avg_tok_per_s": round(total_tokens_seen / max(1e-6, total_elapsed), 1),
        "best_metrics": best_metrics,
        "history": history,
    }
    (out_path / "train_history.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train PhoneControlGPT (~1M params) on phone-control tokens.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--min-lr", type=float, default=defaults.min_lr)
    parser.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--grad-clip", type=float, default=defaults.grad_clip)
    parser.add_argument("--loss-mode", choices=("weighted", "action_only", "full"), default=defaults.loss_mode)
    parser.add_argument("--obs-loss-weight", type=float, default=defaults.obs_loss_weight)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    parser.add_argument("--num-threads", type=int, default=defaults.num_threads)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-gen-val", type=int, default=200)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--init-from", default=None, help="Optional checkpoint path to initialize weights for Stage-2 polish/fine-tuning")
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        loss_mode=args.loss_mode,
        obs_loss_weight=args.obs_loss_weight,
        dropout=args.dropout,
        device_arg=args.device,
        amp_arg=args.amp,
        num_threads=args.num_threads,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        seed=args.seed,
        max_gen_val=args.max_gen_val,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()

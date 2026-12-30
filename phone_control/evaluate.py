"""Offline and closed-loop simulator evaluation for PhoneControlGPT checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from .actions import action_equal, format_action_human, parse_action, resolve_action_index
from .config import ModelConfig
from .dataset import ActionSFTDataset, load_test_tasks
from .model import PhoneControlGPT
from .simulator import PhoneSimulator
from .tokenizer import ByteBPETokenizer
from .train import resolve_device


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "auto",
) -> tuple[PhoneControlGPT, ByteBPETokenizer, dict[str, Any], torch.device]:
    dev = resolve_device(device) if isinstance(device, str) else device
    payload = torch.load(Path(checkpoint_path), map_location=dev, weights_only=True)
    model_cfg = ModelConfig(**payload["model_config"])
    tok = ByteBPETokenizer.from_dict(payload["tokenizer"])
    model = PhoneControlGPT(model_cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tok, payload, dev


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


@torch.no_grad()
def evaluate_offline(
    model: PhoneControlGPT,
    tok: ByteBPETokenizer,
    test_jsonl: str | Path,
    device: torch.device,
    *,
    max_samples: int = 0,
) -> dict[str, Any]:
    ds = ActionSFTDataset(test_jsonl, max_seq_len=model.config.max_seq_len)
    n = len(ds) if max_samples <= 0 else min(len(ds), max_samples)

    exact = 0
    verb_ok = 0
    target_ok = 0
    type_total = 0
    type_text_ok = 0
    invalid = 0
    latencies_ms: list[float] = []

    app_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    kind_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    examples_ok: list[dict[str, str]] = []
    examples_err: list[dict[str, str]] = []

    for i in range(n):
        ids, act_pos = ds.samples[i]
        meta = ds.meta[i]
        gold = parse_action(meta["action"])
        assert gold is not None

        prompt = torch.tensor([ids[: act_pos + 1]], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = model.generate(prompt, max_new_tokens=36, eos_id=tok.eos_id, temperature=0.0, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_raw = tok.decode(gen_ids[0].tolist(), skip_special_tokens=False)
        pred = parse_action(pred_raw)

        is_exact = action_equal(pred, gold)
        if pred is None:
            invalid += 1
        elif pred.kind == gold.kind:
            verb_ok += 1
            if pred.target == gold.target:
                target_ok += 1
        if gold.kind == "TYPE":
            type_total += 1
            if pred is not None and pred.kind == "TYPE":
                pt = " ".join((pred.text or "").strip().split())
                gt = " ".join((gold.text or "").strip().split())
                if pt == gt:
                    type_text_ok += 1

        if is_exact:
            exact += 1
            app_stats[meta["app"]][0] += 1
            kind_stats[meta["action_kind"]][0] += 1
            if len(examples_ok) < 4:
                examples_ok.append(
                    {
                        "app": meta["app"],
                        "gold": format_action_human(gold),
                        "pred": format_action_human(pred) if pred else pred_raw,
                    }
                )
        else:
            if len(examples_err) < 6:
                examples_err.append(
                    {
                        "app": meta["app"],
                        "task_kind": meta["task_kind"],
                        "gold": format_action_human(gold),
                        "pred": format_action_human(pred) if pred else pred_raw.strip(),
                    }
                )

        app_stats[meta["app"]][1] += 1
        kind_stats[meta["action_kind"]][1] += 1

    return {
        "samples": n,
        "exact_match_pct": round(100.0 * exact / max(1, n), 2),
        "verb_match_pct": round(100.0 * verb_ok / max(1, n), 2),
        "target_match_pct": round(100.0 * target_ok / max(1, n), 2),
        "type_text_match_pct": round(100.0 * type_text_ok / max(1, type_total), 2) if type_total else 0.0,
        "invalid_parse_count": invalid,
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 3),
        "per_app_exact_pct": {
            app: round(100.0 * ok / max(1, tot), 2) for app, (ok, tot) in sorted(app_stats.items())
        },
        "per_kind_exact_pct": {
            k: round(100.0 * ok / max(1, tot), 2) for k, (ok, tot) in sorted(kind_stats.items())
        },
        "sample_hits": examples_ok,
        "sample_errors": examples_err,
    }


@torch.no_grad()
def evaluate_closed_loop(
    model: PhoneControlGPT,
    tok: ByteBPETokenizer,
    test_tasks_path: str | Path,
    device: torch.device,
    *,
    max_steps: int = 8,
    seed: int = 42,
    resolve_labels: bool = False,
) -> dict[str, Any]:
    tasks = load_test_tasks(test_tasks_path)
    sim = PhoneSimulator(seed=seed + 777, shuffle_ui=True)

    solved = 0
    solved_steps: list[int] = []
    all_steps: list[int] = []
    latencies_ms: list[float] = []
    app_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    failures: list[dict[str, Any]] = []

    for task in tasks:
        sim.prepare_task(task)
        trace: list[str] = []
        done = False
        for _ in range(max_steps):
            obs = sim.format_observation(task.goal)
            prompt_ids = tok.encode(obs, add_bos=True, add_eos=False)
            prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_ids = model.generate(prompt, max_new_tokens=36, eos_id=tok.eos_id, temperature=0.0, use_cache=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_raw = tok.decode(gen_ids[0].tolist(), skip_special_tokens=False)
            pred = parse_action(pred_raw)
            if pred is None:
                trace.append(f"INVALID({pred_raw.strip()})")
                break
            if resolve_labels:
                pred = resolve_action_index(pred, sim.get_elements())
            trace.append(format_action_human(pred))
            sim.step(pred)
            if pred.kind == "DONE":
                done = True
                break

        ok = sim.is_goal_satisfied(task)
        app_stats[task.app][1] += 1
        all_steps.append(sim.steps_taken)
        if ok:
            solved += 1
            solved_steps.append(sim.steps_taken)
            app_stats[task.app][0] += 1
        elif len(failures) < 10:
            failures.append(
                {
                    "app": task.app,
                    "kind": task.kind,
                    "goal": task.goal,
                    "initial_app": task.initial_app,
                    "done_emitted": done,
                    "trace": trace,
                }
            )

    return {
        "tasks": len(tasks),
        "solved": solved,
        "success_rate_pct": round(100.0 * solved / max(1, len(tasks)), 2),
        "avg_steps_solved": round(sum(solved_steps) / max(1, len(solved_steps)), 2),
        "avg_steps_all": round(sum(all_steps) / max(1, len(all_steps)), 2),
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 3),
        "per_app_success_pct": {
            app: round(100.0 * ok / max(1, tot), 2) for app, (ok, tot) in sorted(app_stats.items())
        },
        "sample_failures": failures,
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    *,
    device_arg: str = "auto",
    max_offline: int = 0,
    max_steps: int = 8,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    ckpt = Path(checkpoint_path)
    data = Path(data_dir)
    model, tok, payload, device = load_checkpoint(ckpt, device=device_arg)
    param_counts = model.count_parameters()

    offline = evaluate_offline(model, tok, data / "test.jsonl", device=device, max_samples=max_offline)
    closed_loop = evaluate_closed_loop(
        model, tok, data / "test_tasks.json", device=device, max_steps=max_steps, seed=seed, resolve_labels=False
    )
    closed_loop_resolved = evaluate_closed_loop(
        model, tok, data / "test_tasks.json", device=device, max_steps=max_steps, seed=seed, resolve_labels=True
    )

    report = {
        "checkpoint": str(ckpt),
        "checkpoint_mb": round(ckpt.stat().st_size / (1024 * 1024), 3),
        "device": str(device),
        "param_counts": param_counts,
        "train_metrics": payload.get("metrics", {}),
        "offline": offline,
        "closed_loop": closed_loop,
        "closed_loop_resolved": closed_loop_resolved,
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PhoneControlGPT checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/phone_control_1m.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-offline", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="artifacts/eval_report.json")
    args = parser.parse_args()

    report = evaluate_checkpoint(
        args.checkpoint,
        args.data_dir,
        device_arg=args.device,
        max_offline=args.max_offline,
        max_steps=args.max_steps,
        seed=args.seed,
        out_path=args.out,
    )
    print(json.dumps(
        {
            "params": report["param_counts"]["total"],
            "checkpoint_mb": report["checkpoint_mb"],
            "offline_exact_pct": report["offline"]["exact_match_pct"],
            "offline_verb_pct": report["offline"]["verb_match_pct"],
            "type_text_pct": report["offline"]["type_text_match_pct"],
            "closed_loop_strict_pct": report["closed_loop"]["success_rate_pct"],
            "closed_loop_grounded_pct": report["closed_loop_resolved"]["success_rate_pct"],
            "closed_loop_latency_ms": report["closed_loop"]["mean_latency_ms"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()

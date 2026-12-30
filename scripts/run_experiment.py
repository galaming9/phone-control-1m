"""One-command end-to-end experiment: build 1M-token corpus -> train -> evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phone_control.dataset import build_corpus
from phone_control.evaluate import evaluate_checkpoint
from phone_control.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PhoneControlLM 1M-token experiment.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--target-tokens", type=int, default=1_000_000)
    parser.add_argument("--val-tokens", type=int, default=80_000)
    parser.add_argument("--test-tokens", type=int, default=80_000)
    parser.add_argument("--vocab-size", type=int, default=1152)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--loss-mode", choices=("weighted", "action_only", "full"), default="weighted")
    parser.add_argument("--obs-loss-weight", type=float, default=0.10)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-offline", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-data", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_data and (data_dir / "train.jsonl").exists():
        corpus_stats = json.loads((data_dir / "corpus_stats.json").read_text(encoding="utf-8"))
        print(f"[data] Reusing existing corpus at {data_dir} ({corpus_stats['train']['total_tokens']:,} train tokens)")
    else:
        print(f"[data] Building corpus targeting {args.target_tokens:,} train tokens (vocab={args.vocab_size})...")
        corpus_stats = build_corpus(
            data_dir,
            target_tokens=args.target_tokens,
            val_tokens=args.val_tokens,
            test_tokens=args.test_tokens,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
        print(
            f"[data] Done: train={corpus_stats['train']['total_tokens']:,} tok "
            f"({corpus_stats['train']['steps']:,} steps), "
            f"val={corpus_stats['val']['total_tokens']:,} tok, "
            f"test={corpus_stats['test']['total_tokens']:,} tok"
        )

    train_summary = train_model(
        data_dir=data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        loss_mode=args.loss_mode,
        obs_loss_weight=args.obs_loss_weight,
        device_arg=args.device,
        amp_arg=args.amp,
        num_threads=args.num_threads,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    eval_report = evaluate_checkpoint(
        train_summary["checkpoint"],
        data_dir,
        device_arg=args.device,
        max_offline=args.max_offline,
        seed=args.seed,
        out_path=artifacts_dir / "eval_report.json",
    )

    exp_report = {
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "corpus": corpus_stats,
        "training": train_summary,
        "evaluation": eval_report,
    }
    report_path = artifacts_dir / "experiment_report.json"
    report_path.write_text(json.dumps(exp_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ EXPERIMENT SUMMARY ================")
    print(f"Parameters       : {eval_report['param_counts']['total']:,} ({eval_report['param_counts']['total']/1e6:.4f}M)")
    print(f"Train Tokens     : {corpus_stats['train']['total_tokens']:,} ({train_summary['total_tokens_seen']:,} seen)")
    print(f"Device           : {eval_report['device']} | Time: {train_summary['total_elapsed_s']}s | {train_summary['avg_tok_per_s']:,.0f} tok/s")
    print(f"Checkpoint Size  : {eval_report['checkpoint_mb']:.3f} MB")
    print(f"Offline Exact    : {eval_report['offline']['exact_match_pct']:.2f}% (verb={eval_report['offline']['verb_match_pct']:.2f}%, target={eval_report['offline']['target_match_pct']:.2f}%, type={eval_report['offline']['type_text_match_pct']:.2f}%)")
    print(f"Closed-Loop 100  : {eval_report['closed_loop']['success_rate_pct']:.2f}% ({eval_report['closed_loop']['solved']}/{eval_report['closed_loop']['tasks']}) | avg_steps={eval_report['closed_loop']['avg_steps_solved']}")
    print(f"Latency (ms/step): mean={eval_report['closed_loop']['mean_latency_ms']:.3f} | p95={eval_report['closed_loop']['p95_latency_ms']:.3f}")
    print(f"Report saved to  : {report_path}")
    print("====================================================")


if __name__ == "__main__":
    main()

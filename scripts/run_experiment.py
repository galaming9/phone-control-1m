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
    parser.add_argument("--polish-epochs", type=int, default=8)
    parser.add_argument("--polish-lr", type=float, default=6e-4)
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

    stage1_eval = evaluate_checkpoint(
        train_summary["checkpoint"],
        data_dir,
        device_arg=args.device,
        max_offline=args.max_offline,
        seed=args.seed,
        out_path=artifacts_dir / "eval_stage1_report.json",
    )

    polish_summary = None
    final_eval = stage1_eval
    final_ckpt = train_summary["checkpoint"]
    if args.polish_epochs > 0:
        print(
            f"[polish] Stage-2 action_only polish: epochs={args.polish_epochs}, "
            f"lr={args.polish_lr}, init_from={train_summary['checkpoint']}"
        )
        polish_dir = Path(args.out_dir) / "stage2"
        polish_summary = train_model(
            data_dir=data_dir,
            out_dir=polish_dir,
            epochs=args.polish_epochs,
            batch_size=args.batch_size,
            lr=args.polish_lr,
            min_lr=2e-5,
            weight_decay=0.01,
            dropout=0.0,
            loss_mode="action_only",
            device_arg=args.device,
            amp_arg=args.amp,
            num_threads=args.num_threads,
            eval_every=max(1, args.eval_every // 2),
            max_steps=args.max_steps,
            seed=args.seed + 1,
            init_from=train_summary["checkpoint"],
        )
        stage2_eval = evaluate_checkpoint(
            polish_summary["checkpoint"],
            data_dir,
            device_arg=args.device,
            max_offline=args.max_offline,
            seed=args.seed,
            out_path=artifacts_dir / "eval_stage2_report.json",
        )
        s1_key = (
            stage1_eval["closed_loop"]["success_rate_pct"],
            stage1_eval["closed_loop_resolved"]["success_rate_pct"],
            stage1_eval["offline"]["exact_match_pct"],
        )
        s2_key = (
            stage2_eval["closed_loop"]["success_rate_pct"],
            stage2_eval["closed_loop_resolved"]["success_rate_pct"],
            stage2_eval["offline"]["exact_match_pct"],
        )
        if s2_key >= s1_key:
            import shutil

            final_ckpt = train_summary["checkpoint"]
            shutil.copy2(polish_summary["checkpoint"], final_ckpt)
            final_eval = dict(stage2_eval)
            final_eval["checkpoint"] = str(final_ckpt)
            final_eval["selected_stage"] = "stage2_action_only"
        else:
            final_eval = dict(stage1_eval)
            final_eval["selected_stage"] = "stage1_weighted"
    else:
        final_eval = dict(stage1_eval)
        final_eval["selected_stage"] = "stage1_weighted"

    (artifacts_dir / "eval_report.json").write_text(
        json.dumps(final_eval, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    exp_report = {
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "corpus": corpus_stats,
        "training": train_summary,
        "polish": polish_summary,
        "evaluation": final_eval,
    }
    report_path = artifacts_dir / "experiment_report.json"
    report_path.write_text(json.dumps(exp_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ EXPERIMENT SUMMARY ================")
    print(f"Selected Stage   : {final_eval['selected_stage']}")
    print(f"Parameters       : {final_eval['param_counts']['total']:,} ({final_eval['param_counts']['total']/1e6:.4f}M)")
    print(f"Train Tokens     : {corpus_stats['train']['total_tokens']:,} (Stage 1 seen: {train_summary['total_tokens_seen']:,})")
    print(f"Device           : {final_eval['device']} | Stage1 Time: {train_summary['total_elapsed_s']}s | {train_summary['avg_tok_per_s']:,.0f} tok/s")
    print(f"Checkpoint Size  : {final_eval['checkpoint_mb']:.3f} MB")
    print(f"Offline Exact    : {final_eval['offline']['exact_match_pct']:.2f}% (verb={final_eval['offline']['verb_match_pct']:.2f}%, target={final_eval['offline']['target_match_pct']:.2f}%, type={final_eval['offline']['type_text_match_pct']:.2f}%)")
    print(f"Closed-Loop Strict  : {final_eval['closed_loop']['success_rate_pct']:.2f}% ({final_eval['closed_loop']['solved']}/{final_eval['closed_loop']['tasks']}) | avg_steps={final_eval['closed_loop']['avg_steps_solved']}")
    print(f"Closed-Loop Grounded: {final_eval['closed_loop_resolved']['success_rate_pct']:.2f}% ({final_eval['closed_loop_resolved']['solved']}/{final_eval['closed_loop_resolved']['tasks']}) | avg_steps={final_eval['closed_loop_resolved']['avg_steps_solved']}")
    print(f"Latency (ms/step): mean={final_eval['closed_loop']['mean_latency_ms']:.3f} | p95={final_eval['closed_loop']['p95_latency_ms']:.3f}")
    print(f"Report saved to  : {report_path}")
    print("====================================================")


if __name__ == "__main__":
    main()

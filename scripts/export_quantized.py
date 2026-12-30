"""Export dynamic INT8 quantized checkpoint and benchmark FP32 vs INT8 on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phone_control.actions import action_equal, parse_action
from phone_control.dataset import ActionSFTDataset
from phone_control.evaluate import load_checkpoint


def _quantize_dynamic(model: nn.Module) -> tuple[nn.Module, str]:
    try:
        from torch.ao.quantization import quantize_dynamic

        qmodel = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        return qmodel, "torch.ao.quantization.quantize_dynamic"
    except Exception as first_err:
        try:
            qmodel = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
            return qmodel, "torch.quantization.quantize_dynamic"
        except Exception as second_err:
            raise RuntimeError(
                f"Dynamic INT8 quantization unavailable: ao={first_err!r}, legacy={second_err!r}"
            ) from second_err


@torch.no_grad()
def _bench_model(model: nn.Module, prompts: list[tuple[torch.Tensor, str]], tok) -> tuple[list[str], float]:
    preds: list[str] = []
    # Warm-up
    for prompt, _ in prompts[:3]:
        _ = model.generate(prompt, max_new_tokens=16, eos_id=tok.eos_id, temperature=0.0, use_cache=True)

    t0 = time.perf_counter()
    for prompt, _ in prompts:
        gen = model.generate(prompt, max_new_tokens=28, eos_id=tok.eos_id, temperature=0.0, use_cache=True)
        preds.append(tok.decode(gen[0].tolist(), skip_special_tokens=False))
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(prompts))
    return preds, mean_ms


def _pack_weight_only_int8(state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Portable symmetric per-row INT8 weight-only fallback if runtime lacks qint8 kernels."""
    packed: dict[str, Any] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim == 2 and t.numel() >= 1024:
            max_abs = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = (max_abs / 127.0).to(torch.float16)
            q = torch.round(t / scale.float()).clamp(-127, 127).to(torch.int8)
            packed[k] = {"q": q, "scale": scale}
        else:
            packed[k] = t.to(torch.float16) if t.is_floating_point() else t
    return packed


def _unpack_weight_only_int8(packed: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in packed.items():
        if isinstance(v, dict) and "q" in v:
            out[k] = v["q"].float() * v["scale"].float()
        else:
            out[k] = v.float() if v.is_floating_point() else v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark INT8 quantized PhoneControlGPT.")
    parser.add_argument("--checkpoint", default="checkpoints/phone_control_1m.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="checkpoints/phone_control_1m_int8.pt")
    parser.add_argument("--report", default="artifacts/quantized_report.json")
    parser.add_argument("--samples", type=int, default=80)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    fp32_model, tok, payload, _ = load_checkpoint(ckpt_path, device="cpu")
    ds_path = Path(args.data_dir) / "test.jsonl"
    prompts: list[tuple[torch.Tensor, str]] = []
    if ds_path.exists():
        ds = ActionSFTDataset(ds_path, max_seq_len=fp32_model.config.max_seq_len)
        stride = max(1, len(ds) // max(1, args.samples))
        for idx in range(0, len(ds), stride):
            if len(prompts) >= args.samples:
                break
            ids, act_pos = ds.samples[idx]
            prompts.append((torch.tensor([ids[: act_pos + 1]], dtype=torch.long), ds.meta[idx]["action"]))
    else:
        sample_obs = '<GOAL> nyalakan wifi\n<APP> home\n<HIST> none\n<UI>\nbtn "Settings" => 0\n<ACT>'
        p = torch.tensor([tok.encode(sample_obs, add_bos=True)], dtype=torch.long)
        prompts = [(p, "<OPEN> settings")]

    fp32_preds, fp32_ms = _bench_model(fp32_model, prompts, tok)
    fp32_mb = ckpt_path.stat().st_size / (1024 * 1024)

    mode = ""
    try:
        qmodel, mode = _quantize_dynamic(fp32_model)
        # Re-tie note: dynamic quantization converts lm_head separately, which is fine for CPU inference.
        torch.save(
            {
                "quantization": "dynamic_int8",
                "backend": mode,
                "model_state_dict": qmodel.state_dict(),
                "model_config": payload["model_config"],
                "tokenizer": payload["tokenizer"],
            },
            out_path,
        )
        int8_preds, int8_ms = _bench_model(qmodel, prompts, tok)
    except Exception as exc:
        mode = f"weight_only_int8_storage (fallback: {exc})"
        packed = _pack_weight_only_int8(fp32_model.state_dict())
        torch.save(
            {
                "quantization": "weight_only_int8",
                "backend": mode,
                "packed_state_dict": packed,
                "model_config": payload["model_config"],
                "tokenizer": payload["tokenizer"],
            },
            out_path,
        )
        unpacked = _unpack_weight_only_int8(packed)
        fp32_model.load_state_dict(unpacked)
        int8_preds, int8_ms = _bench_model(fp32_model, prompts, tok)

    int8_mb = out_path.stat().st_size / (1024 * 1024)
    agree = 0
    gold_fp32 = 0
    gold_int8 = 0
    for (__, gold_raw), p_fp32, p_int8 in zip(prompts, fp32_preds, int8_preds):
        a_gold = parse_action(gold_raw)
        a_fp32 = parse_action(p_fp32)
        a_int8 = parse_action(p_int8)
        if action_equal(a_fp32, a_int8):
            agree += 1
        if action_equal(a_fp32, a_gold):
            gold_fp32 += 1
        if action_equal(a_int8, a_gold):
            gold_int8 += 1

    report = {
        "mode": mode,
        "samples": len(prompts),
        "fp32_mb": round(fp32_mb, 3),
        "int8_mb": round(int8_mb, 3),
        "size_reduction_pct": round(100.0 * (1.0 - int8_mb / max(1e-9, fp32_mb)), 2),
        "fp32_cpu_ms": round(fp32_ms, 3),
        "int8_cpu_ms": round(int8_ms, 3),
        "agreement_pct": round(100.0 * agree / max(1, len(prompts)), 2),
        "fp32_exact_pct": round(100.0 * gold_fp32 / max(1, len(prompts)), 2),
        "int8_exact_pct": round(100.0 * gold_int8 / max(1, len(prompts)), 2),
        "output_path": str(out_path),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

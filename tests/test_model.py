"""Unit tests for PhoneControlGPT architecture, masking, causality, and KV-cache."""

import torch

from phone_control.config import ModelConfig
from phone_control.dataset import collate_action_batch
from phone_control.model import PhoneControlGPT


def test_exact_parameter_count() -> None:
    cfg = ModelConfig()
    model = PhoneControlGPT(cfg)
    counts = model.count_parameters()
    assert counts["total"] == 1_003_136
    assert counts["trainable"] == 1_003_136
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_action_only_loss_masking_exact_boundary() -> None:
    # Sequence: [<BOS>=1, 30, 31, <ACT>=3, <TAP>=9, 50, <EOS>=2]
    seq = [1, 30, 31, 3, 9, 50, 2]
    act_pos = 3
    x, y = collate_action_batch([(seq, act_pos)], pad_id=0, loss_mode="action_only", max_seq_len=32)

    assert x[0, act_pos].item() == 3  # <ACT>
    assert y[0, act_pos].item() == 9  # First supervised token is <TAP>
    assert torch.all(y[0, :act_pos] == -100)
    assert y[0, act_pos:].tolist() == [9, 50, 2]


def test_causal_invariance() -> None:
    torch.manual_seed(0)
    model = PhoneControlGPT(ModelConfig(dropout=0.0)).eval()
    seq_a = torch.tensor([[1, 20, 21, 22, 23, 24, 25]], dtype=torch.long)
    seq_b = torch.tensor([[1, 20, 21, 22, 99, 88, 77]], dtype=torch.long)

    with torch.no_grad():
        la, _, _ = model(seq_a)
        lb, _, _ = model(seq_b)

    assert torch.allclose(la[:, :4, :], lb[:, :4, :], atol=1e-5)
    assert not torch.allclose(la[:, 5:, :], lb[:, 5:, :], atol=1e-3)


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(1)
    model = PhoneControlGPT(ModelConfig(dropout=0.0)).eval()
    prompt = torch.tensor([[1, 4, 25, 26, 5, 30, 3]], dtype=torch.long)
    extra = torch.tensor([[9, 45, 2]], dtype=torch.long)
    full_seq = torch.cat([prompt, extra], dim=1)

    with torch.no_grad():
        full_logits, _, _ = model(full_seq, use_cache=False)

        prefill_logits, _, caches = model(prompt, start_pos=0, use_cache=True)
        assert torch.allclose(prefill_logits, full_logits[:, : prompt.shape[1], :], atol=1e-4)

        cur_pos = prompt.shape[1]
        for step in range(extra.shape[1]):
            tok_step = extra[:, step : step + 1]
            step_logits, _, caches = model(tok_step, kv_caches=caches, start_pos=cur_pos, use_cache=True)
            expected = full_logits[:, cur_pos : cur_pos + 1, :]
            assert torch.allclose(step_logits, expected, atol=1e-4), (
                f"Mismatch at step {step}: max diff={(step_logits - expected).abs().max().item()}"
            )
            cur_pos += 1

        # Greedy generate with and without KV cache must produce identical IDs
        gen_cached = model.generate(prompt, max_new_tokens=8, eos_id=2, temperature=0.0, use_cache=True)
        gen_nocache = model.generate(prompt, max_new_tokens=8, eos_id=2, temperature=0.0, use_cache=False)
        assert torch.equal(gen_cached, gen_nocache)

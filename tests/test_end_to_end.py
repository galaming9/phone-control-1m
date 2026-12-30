"""End-to-end smoke test: mini corpus -> train -> safe save/reload -> agent rollout."""

import torch

from phone_control.agent import PhoneControlAgent
from phone_control.dataset import build_corpus
from phone_control.evaluate import evaluate_checkpoint, load_checkpoint
from phone_control.simulator import PhoneSimulator
from phone_control.train import train_model


def test_end_to_end_pipeline(tmp_path) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    stats = build_corpus(
        data_dir,
        target_tokens=20_000,
        val_tokens=4_000,
        test_tokens=4_000,
        vocab_size=1152,
        warmup_episodes=150,
        n_test_tasks=10,
        seed=99,
    )
    assert stats["train"]["total_tokens"] >= 20_000

    summary = train_model(
        data_dir=data_dir,
        out_dir=ckpt_dir,
        epochs=1,
        batch_size=8,
        lr=3e-3,
        loss_mode="weighted",
        obs_loss_weight=0.15,
        device_arg="cpu",
        eval_every=10,
        max_steps=12,
        max_gen_val=10,
        seed=99,
    )
    ckpt_path = summary["checkpoint"]

    # Confirm strict PyTorch weights_only=True load succeeds
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "model_state_dict" in payload and "model_config" in payload and "tokenizer" in payload

    model, tok, _, dev = load_checkpoint(ckpt_path, device="cpu")
    assert dev.type == "cpu"
    assert model.count_parameters()["total"] > 0
    assert tok.vocab_size == stats["vocab_size"]

    agent = PhoneControlAgent.from_checkpoint(ckpt_path, device="cpu")
    sim = PhoneSimulator(seed=1, shuffle_ui=False)
    obs = sim.format_observation("nyalakan wifi")
    action, raw, lat_ms = agent.predict_action(obs)
    assert isinstance(raw, str)
    assert lat_ms >= 0.0
    if action is not None:
        sim.step(action)

    report = evaluate_checkpoint(ckpt_path, data_dir, device_arg="cpu", max_offline=12, max_steps=3, seed=99)
    assert report["offline"]["samples"] == 12
    assert report["closed_loop"]["tasks"] == 10

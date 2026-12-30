"""CLI agent for running PhoneControlGPT in virtual simulator, interactive REPL, or ADB mode."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from .actions import Action, format_action_human, parse_action, resolve_action_index
from .adb_bridge import (
    ADBPhoneController,
    SAMPLE_SETTINGS_XML,
    format_adb_observation,
    parse_uiautomator_xml,
)
from .evaluate import load_checkpoint
from .simulator import PhoneSimulator


class PhoneControlAgent:
    """Wrapper pairing a loaded PhoneControlGPT checkpoint with its tokenizer."""

    def __init__(self, model, tok, device: torch.device) -> None:
        self.model = model
        self.tok = tok
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str = "auto") -> "PhoneControlAgent":
        model, tok, _, dev = load_checkpoint(checkpoint_path, device=device)
        return cls(model, tok, dev)

    @torch.no_grad()
    def predict_action(self, obs_text: str, max_new_tokens: int = 36) -> tuple[Action | None, str, float]:
        ids = self.tok.encode(obs_text, add_bos=True, add_eos=False)
        prompt = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = self.model.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            eos_id=self.tok.eos_id,
            temperature=0.0,
            use_cache=True,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw = self.tok.decode(gen_ids[0].tolist(), skip_special_tokens=False)
        action = parse_action(raw)
        return action, raw.strip(), latency_ms


def run_sim_episode(
    agent: PhoneControlAgent,
    goal: str,
    *,
    start_app: str = "home",
    max_steps: int = 8,
    seed: int = 42,
    sim: PhoneSimulator | None = None,
    resolve_labels: bool = True,
) -> None:
    phone = sim if sim is not None else PhoneSimulator(seed=seed, shuffle_ui=False)
    if sim is None:
        phone.reset(initial_app=start_app)
    else:
        phone.history.clear()
        phone.steps_taken = 0
        phone.done = False

    print(f"\n=== GOAL: {goal} (start_app={phone.current_app}) ===")
    for step_idx in range(1, max_steps + 1):
        obs = phone.format_observation(goal)
        action, raw, lat_ms = agent.predict_action(obs)
        if action is None:
            print(f"[step {step_idx}] INVALID OUTPUT: {raw!r} ({lat_ms:.2f} ms)")
            break
        if resolve_labels:
            action = resolve_action_index(action, phone.get_elements())
        ok, info = phone.step(action)
        print(
            f"[step {step_idx}] app={phone.current_app:10s} | "
            f"action={format_action_human(action):28s} | ok={ok} ({info}) | {lat_ms:.2f} ms"
        )
        if action.kind == "DONE":
            break


def run_interactive(
    agent: PhoneControlAgent,
    *,
    start_app: str = "home",
    max_steps: int = 8,
    seed: int = 42,
    resolve_labels: bool = True,
) -> None:
    phone = PhoneSimulator(seed=seed, shuffle_ui=False)
    phone.reset(initial_app=start_app)
    print("PhoneControlLM Interactive Simulator")
    print("Ketik perintah bahasa Indonesia/Inggris. Perintah khusus: :state, :reset, :quit\n")
    while True:
        try:
            goal = input("Goal> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar.")
            break
        if not goal:
            continue
        if goal in (":q", ":quit", "exit"):
            break
        if goal == ":reset":
            phone.reset(initial_app=start_app)
            print("Simulator di-reset ke home.")
            continue
        if goal == ":state":
            print(f"app={phone.current_app} screen={phone.screen} page={phone.scroll_page}")
            for el in phone.get_elements():
                print(" ", el.format_line())
            continue
        run_sim_episode(agent, goal, max_steps=max_steps, sim=phone, resolve_labels=resolve_labels)


def run_adb(
    agent: PhoneControlAgent,
    goal: str,
    *,
    dry_run: bool = True,
    mock_xml: bool = False,
    serial: str | None = None,
    max_steps: int = 8,
    resolve_labels: bool = True,
) -> None:
    ctrl = ADBPhoneController(serial=serial)
    history: list[Action] = []
    if mock_xml:
        elements = parse_uiautomator_xml(SAMPLE_SETTINGS_XML)
        app = "settings"
        obs = format_adb_observation(goal, app, elements, history)
        action, raw, lat_ms = agent.predict_action(obs)
        print(f"=== ADB MOCK-XML ({'DRY-RUN' if dry_run else 'EXECUTE'}) ===")
        print(obs)
        if action is None:
            print(f"INVALID OUTPUT: {raw!r} ({lat_ms:.2f} ms)")
            return
        if resolve_labels:
            action = resolve_action_index(action, elements)
        cmds = ctrl.execute_action(action, elements, dry_run=True)
        print(f"Predicted: {format_action_human(action)} ({lat_ms:.2f} ms)")
        for cmd in cmds:
            print(f"  ADB> {cmd}")
        return

    devices = ctrl.list_devices()
    if not devices:
        raise RuntimeError("Tidak ada perangkat Android terhubung via ADB. Aktifkan USB/Wi-Fi debugging atau gunakan --mock-xml.")
    if serial is None:
        ctrl.serial = devices[0]
    print(f"=== ADB LIVE ({ctrl.serial}) mode={'DRY-RUN' if dry_run else 'EXECUTE'} ===")
    for step_idx in range(1, max_steps + 1):
        app = ctrl.get_foreground_app()
        elements = ctrl.dump_ui()
        obs = format_adb_observation(goal, app, elements, history)
        action, raw, lat_ms = agent.predict_action(obs)
        if action is None:
            print(f"[step {step_idx}] INVALID OUTPUT: {raw!r} ({lat_ms:.2f} ms)")
            break
        if resolve_labels:
            action = resolve_action_index(action, elements)
        cmds = ctrl.execute_action(action, elements, dry_run=dry_run)
        print(f"[step {step_idx}] app={app} | {format_action_human(action)} ({lat_ms:.2f} ms)")
        for cmd in cmds:
            print(f"  ADB> {cmd}")
        history.append(action)
        if action.kind == "DONE":
            break
        if dry_run:
            print("[dry-run] Berhenti setelah 1 langkah karena aksi tidak dikirim ke perangkat.")
            break
        time.sleep(0.8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhoneControlGPT agent.")
    parser.add_argument("--checkpoint", default="checkpoints/phone_control_1m.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--mode", choices=("sim", "interactive", "adb"), default="sim")
    parser.add_argument("--goal", default="")
    parser.add_argument("--start-app", default="home")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock-xml", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print ADB commands without executing (default behavior)")
    parser.add_argument("--execute", action="store_true", help="Actually execute ADB commands (default is dry-run)")
    parser.add_argument("--no-label-resolve", action="store_true", help="Disable unambiguous label-name index resolution")
    parser.add_argument("--serial", default=None)
    args = parser.parse_args()

    resolve_labels = not args.no_label_resolve
    agent = PhoneControlAgent.from_checkpoint(args.checkpoint, device=args.device)
    if args.mode == "interactive":
        run_interactive(
            agent,
            start_app=args.start_app,
            max_steps=args.max_steps,
            seed=args.seed,
            resolve_labels=resolve_labels,
        )
    elif args.mode == "adb":
        if not args.goal:
            parser.error("--goal is required for --mode adb")
        run_adb(
            agent,
            args.goal,
            dry_run=not args.execute,
            mock_xml=args.mock_xml,
            serial=args.serial,
            max_steps=args.max_steps,
            resolve_labels=resolve_labels,
        )
    else:
        if not args.goal:
            parser.error("--goal is required for --mode sim")
        run_sim_episode(
            agent,
            args.goal,
            start_app=args.start_app,
            max_steps=args.max_steps,
            seed=args.seed,
            resolve_labels=resolve_labels,
        )


if __name__ == "__main__":
    main()

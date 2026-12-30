"""Tests for the 10-app stateful PhoneSimulator and oracle policy."""

import random

from phone_control.config import APP_NAMES
from phone_control.dataset import sample_task
from phone_control.simulator import PhoneSimulator


def test_all_apps_render_compact_observations() -> None:
    sim = PhoneSimulator(seed=7, shuffle_ui=True)
    for app in APP_NAMES:
        sim.reset(initial_app=app)
        obs = sim.format_observation(f"test goal {app}")
        assert obs.startswith("<GOAL> ")
        assert f"<APP> {app}\n" in obs
        assert "<UI>\n" in obs
        assert obs.endswith("<ACT>")
        assert len(sim.get_elements()) >= 1


def test_oracle_solves_100_percent_across_all_10_apps() -> None:
    rng = random.Random(123)
    sim = PhoneSimulator(seed=456, shuffle_ui=True)
    total = 0
    solved = 0
    for app in APP_NAMES:
        for _ in range(10):
            total += 1
            split = "train" if total % 2 == 0 else "eval"
            task = sample_task(rng, split=split, forced_app=app)
            sim.prepare_task(task)
            for _step in range(8):
                act = sim.oracle_action(task)
                ok, info = sim.step(act)
                assert ok, f"Oracle action {act} failed for {task}: {info}"
                if act.kind == "DONE":
                    break
            assert sim.is_goal_satisfied(task), f"Oracle failed to solve {task}"
            solved += 1
    assert solved == total == 100

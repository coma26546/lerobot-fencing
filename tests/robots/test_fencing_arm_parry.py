# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").

from unittest.mock import MagicMock, patch

import pytest

from lerobot.scripts import lerobot_fencing_arm_parry_test as trial


def test_wait_ignores_soft_hits_until_threshold(monkeypatch, capsys):
    now = 0.0

    def advance(delay):
        nonlocal now
        now += delay

    def read(*args, **kwargs):
        return {"shoulder_yaw": 10 if now < 6 else 40 if now < 126 else 60}

    arm = MagicMock()
    arm.wraparound_safety.is_latched = False
    arm.bus.sync_read.side_effect = read
    monkeypatch.setattr(trial.time, "sleep", advance)
    monkeypatch.setattr(trial.time, "monotonic", lambda: now)
    trial._wait_for_contact(arm, 50)
    assert now >= 126
    assert "deviation=50" in capsys.readouterr().out
    arm.play_recording.assert_not_called()


@pytest.mark.parametrize(("choice", "cancel"), [("replay", False), ("", False), ("", True)])
def test_parry_trial(choice, cancel):
    arm = MagicMock()
    arm.wraparound_safety.is_latched = False
    arm.pose_store.load_recording.return_value.start_positions = None
    config = trial.ParryTestConfig(robot=MagicMock())
    with (
        patch.object(trial, "FencingArm", return_value=arm),
        patch.object(trial, "_wait_for_contact", side_effect=KeyboardInterrupt if cancel else None),
        patch("builtins.input", side_effect=["", choice, ""]),
    ):
        trial.run(config)
    assert arm.move_to_pose.call_args.args == ("parry4",)
    if choice == "replay":
        arm.play_recording.assert_called_once_with("parry4_to_cut5", fps=30, max_step=10)
    else:
        arm.play_recording.assert_not_called()
    arm.move_to_rest.assert_called_once()
    arm.disconnect.assert_called_once()

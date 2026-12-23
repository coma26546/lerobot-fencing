# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").

from unittest.mock import MagicMock, patch

import pytest

from lerobot.robots.fencing_arm import FENCING_ARM_JOINT_KEYS, FencingArmConfig
from lerobot.robots.fencing_arm.telemetry import MOTOR_NAMES
from lerobot.scripts import lerobot_fencing_arm_contact_test as contact


def _config(tmp_path):
    return contact.ContactTestConfig(
        robot=FencingArmConfig(port_1="one", port_2="two", id="test"),
        name="soft hit",
        trials=2,
        baseline_s=1,
        trial_s=1,
        sample_fps=8,
        output_dir=tmp_path,
    )


def test_labeled_contacts(tmp_path, monkeypatch):
    config = _config(tmp_path)
    arm = MagicMock()
    arm.wraparound_safety.is_latched = False
    now = 0.0

    def advance(delay):
        nonlocal now
        now += delay

    def read(register, **kwargs):
        # Two seconds settling, then baseline, quiet trial, and one impact.
        delta = -12 if register == "Present_Current" and now == 4.5 else 0
        return dict.fromkeys(MOTOR_NAMES, 20 + delta)

    def sample():
        arm.telemetry_recorder.capture(arm.bus, dict.fromkeys(FENCING_ARM_JOINT_KEYS, 20))

    arm.bus.sync_read.side_effect = read
    arm.get_observation.side_effect = sample
    monkeypatch.setattr(contact.time, "monotonic", lambda: now)
    monkeypatch.setattr(contact.time, "sleep", advance)
    with patch.object(contact, "FencingArm", return_value=arm), patch("builtins.input"):
        contact.run(config)
    directory = next(tmp_path.glob("*_soft_hit"))
    summary = (directory / "summary.txt").read_text()
    assert "soft hit | parry4 | 24 frames | 8.0 Hz" in summary
    assert "none 2.500(5)" in summary
    assert "20.00     0.00     0.00    12.00" in summary
    assert list(directory.glob("*.svg"))
    arm.move_to_pose.assert_called_once()
    arm.send_action.assert_not_called()
    arm.move_to_rest.assert_called_once()
    arm.disconnect.assert_called_once()


def test_read_failure_disconnects_without_moving(tmp_path):
    arm = MagicMock()
    arm.get_observation.side_effect = OSError("bus")
    with (
        patch.object(contact, "FencingArm", return_value=arm),
        patch("builtins.input"),
        patch.object(contact.time, "sleep"),
        pytest.raises(OSError, match="bus"),
    ):
        contact.run(_config(tmp_path))
    assert arm.telemetry_recorder is None
    arm.move_to_rest.assert_not_called()
    arm.disconnect.assert_called_once()


def test_bad_window_rejected_before_connection(tmp_path):
    config = _config(tmp_path)
    config.trial_s = float("nan")
    with patch.object(contact, "FencingArm") as arm, pytest.raises(ValueError, match="positive"):
        contact.run(config)
    arm.assert_not_called()

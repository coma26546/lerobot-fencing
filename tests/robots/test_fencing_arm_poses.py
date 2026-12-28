# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import json

import pytest

from lerobot.robots.fencing_arm import FENCING_ARM_JOINT_KEYS, FencingArmPoseStore, MotionKeyframe


def _pose(offset: float = 0.0) -> dict[str, float]:
    return {key: index + offset for index, key in enumerate(FENCING_ARM_JOINT_KEYS)}


def test_save_and_load_named_poses(tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)

    store.save("enguard", _pose())
    store.save("lunge", _pose(10.0))

    assert store.names() == ["enguard", "lunge"]
    assert store.load("enguard") == _pose()
    assert store.load("lunge") == _pose(10.0)


def test_save_and_load_motion_keyframes(tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    store.save("cut5__keyframe_01", _pose())
    store.save("cut5__keyframe_02", _pose(10.0))

    store.save_motion("cut5", ["cut5__keyframe_01", "cut5__keyframe_02"])

    assert store.has_motion("cut5")
    assert store.motion_names() == ["cut5"]
    assert store.load_motion("cut5") == [
        MotionKeyframe(pose="cut5__keyframe_01"),
        MotionKeyframe(pose="cut5__keyframe_02"),
    ]


def test_old_pose_file_without_motions_remains_compatible(tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    store.save("enguard", _pose())

    assert not store.has_motion("cut5")


def test_save_and_load_recorded_motion(tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    samples = [
        {"time_s": 0.0, "positions": _pose()},
        {"time_s": 0.1, "positions": _pose(1.0)},
    ]

    store.save_recording("cut5_demo", 30.0, samples)
    recording = store.load_recording("cut5_demo")

    assert recording.sample_fps == 30.0
    assert recording.playback_speed == 1.0
    assert recording.smoothing_window == 1
    assert recording.joint_delays_s == {}
    assert recording.samples == samples
    assert store.recording_names() == ["cut5_demo"]


def test_derived_recording_applies_timed_joint_offset(tmp_path):
    path = tmp_path / "arm.json"
    store = FencingArmPoseStore(path, "motor_degrees", 2.0)
    samples = [
        {"time_s": 0.0, "positions": _pose()},
        {"time_s": 0.5, "positions": _pose()},
        {"time_s": 1.0, "positions": _pose()},
    ]
    store.save_recording("cut5_demo", 30.0, samples)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["recordings"]["cut4_demo"] = {
        "derived_from": "cut5_demo",
        "joint_overlays": {
            "elbow_roll.pos": {
                "offset_deg": 90.0,
                "start_fraction": 0.25,
                "end_fraction": 0.75,
                "easing": "smoothstep",
            }
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    derived = store.load_recording("cut4_demo")

    base_elbow_roll = _pose()["elbow_roll.pos"]
    assert derived.samples[0]["positions"]["elbow_roll.pos"] == base_elbow_roll
    assert derived.samples[1]["positions"]["elbow_roll.pos"] == base_elbow_roll + 45.0
    assert derived.samples[2]["positions"]["elbow_roll.pos"] == base_elbow_roll + 90.0


def test_recording_joint_delays_are_loaded_and_inherited(tmp_path):
    path = tmp_path / "arm.json"
    store = FencingArmPoseStore(path, "motor_degrees", 2.0)
    samples = [
        {"time_s": 0.0, "positions": _pose()},
        {"time_s": 1.0, "positions": _pose(1.0)},
    ]
    store.save_recording("cut5", 30.0, samples)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["recordings"]["cut5"]["joint_delays_s"] = {"wrist_pitch.pos": 0.2}
    data["recordings"]["cut4"] = {
        "derived_from": "cut5",
        "joint_overlays": {
            "elbow_roll.pos": {"offset_deg": 90.0},
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    assert store.load_recording("cut5").joint_delays_s == {"wrist_pitch.pos": 0.2}
    assert store.load_recording("cut4").joint_delays_s == {"wrist_pitch.pos": 0.2}


def test_recording_rejects_negative_joint_delay(tmp_path):
    path = tmp_path / "arm.json"
    store = FencingArmPoseStore(path, "motor_degrees", 2.0)
    store.save_recording(
        "cut5",
        30.0,
        [
            {"time_s": 0.0, "positions": _pose()},
            {"time_s": 1.0, "positions": _pose(1.0)},
        ],
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    data["recordings"]["cut5"]["joint_delays_s"] = {"wrist_pitch.pos": -0.1}
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="non-negative"):
        store.load_recording("cut5")


def test_missing_pose_lists_available_names(tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    store.save("enguard", _pose())

    with pytest.raises(ValueError, match="Available poses: enguard"):
        store.load("lunge")


@pytest.mark.parametrize("name", ["En Garde", "../enguard", "1enguard", ""])
def test_pose_name_must_be_safe(name, tmp_path):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)

    with pytest.raises(ValueError, match="Pose names"):
        store.save(name, _pose())


def test_pose_file_rejects_coordinate_changes(tmp_path):
    path = tmp_path / "arm.json"
    FencingArmPoseStore(path, "motor_degrees", 2.0).save("enguard", _pose())

    with pytest.raises(ValueError, match="coordinate"):
        FencingArmPoseStore(path, "normalized_range_m100_100", 2.0).load("enguard")

def test_direct_drive_preserves_legacy_motor_angles(tmp_path):
    path = tmp_path / "fencing_arm_01.json"
    old = FencingArmPoseStore(path, "motor_degrees", 2.0)
    old.save("rest", _pose(10))
    old.save_recording("parry5", 30, [{"time_s": i, "positions": _pose(i * 30)} for i in (0, 1)])
    original = path.read_bytes()
    direct = FencingArmPoseStore(path, "motor_degrees", 1.0)
    with pytest.warns(UserWarning, match="direct drive"):
        assert direct.load("rest") == _pose(10)
        assert direct.load_recording("parry5") == old.load_recording("parry5")
        assert path.read_bytes() == original
        direct.save("enguard", _pose())
    saved = json.loads(path.read_text())
    assert saved["shoulder_pitch_gear_ratio"] == 1.0
    assert saved["recordings"] == json.loads(original)["recordings"]


def test_other_arms_still_reject_ratio_mismatch(tmp_path):
    path = tmp_path / "another_arm.json"
    FencingArmPoseStore(path, "motor_degrees", 2.0).save("rest", _pose())
    with pytest.raises(ValueError, match="gear ratio"):
        FencingArmPoseStore(path, "motor_degrees", 1.0).load("rest")


@pytest.mark.parametrize("parry", ["parry2", "parry3", "parry4", "parry5"])
def test_riposte_variants(tmp_path, parry):
    from unittest.mock import MagicMock

    from lerobot.robots.fencing_arm import FencingArm
    from lerobot.scripts.lerobot_fencing_arm_poses import (
        RecordMotionConfig,
        RunPoseConfig,
        _play_recording,
        _riposte_variants,
    )

    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    arm = MagicMock()
    arm.pose_store = store
    arm.motion_endpoint.side_effect = lambda name: FencingArm.motion_endpoint(arm, name)
    arm._smooth_recording_samples = FencingArm._smooth_recording_samples
    for cut in (3, 4, 5):
        store.save(f"cut{cut}", _pose(cut))
    store.save_motion("finish", ["cut3", "cut4"])
    assert arm.motion_endpoint("finish") == _pose(4)
    samples = [{"time_s": i, "positions": _pose(i * 2)} for i in range(3)]
    store.save_recording(parry, 1, samples)
    data = json.loads(store.path.read_text())
    data["recordings"][parry].update(trim_end_s=0.5, smoothing_window=3)
    store.path.write_text(json.dumps(data))
    start = arm.motion_endpoint(parry)
    assert start == _pose(2.5)
    name = f"{parry}_to_cut5"
    config = RecordMotionConfig(robot=MagicMock(), motion=name, start_from=parry)
    variants = _riposte_variants(arm, config)
    demonstration = [{"time_s": 0, "positions": start}, {"time_s": 1, "positions": _pose(5)}]
    store.save_recording(name, 1, demonstration, start_positions=start, variants=variants)
    for cut in (3, 4, 5):
        move = f"{parry}_to_cut{cut}"
        assert arm.motion_endpoint(move) == _pose(cut)
        assert store.load_recording(move).samples[0]["positions"] == start
        _play_recording(arm, move, RunPoseConfig(robot=config.robot, pose=move))
        assert arm.move_to_pose.call_args.kwargs["target"] == start
    with pytest.raises(ValueError, match="already exist"):
        _riposte_variants(arm, config)


def test_elbow_target_after_trim_in_playback_and_drills(tmp_path):
    from unittest.mock import MagicMock, patch

    from lerobot.robots.fencing_arm import FencingArm
    from lerobot.robots.fencing_robot.session import MoveSettings, prepare_move

    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    joint = "elbow_roll.pos"
    samples = [{"time_s": t, "positions": _pose(10 * t)} for t in (0, 1.5)]
    store.save_recording("cut3", 30, samples)
    data = json.loads(store.path.read_text())
    data["recordings"]["cut3"].update(
        trim_start_s=0.5,
        joint_targets={
            joint: {"target_deg": 90, "start_fraction": 0.4, "end_fraction": 0.85, "easing": "smoothstep"}
        },
    )
    store.path.write_text(json.dumps(data))
    arm = FencingArm.__new__(FencingArm)
    arm.pose_store = store
    arm.telemetry_recorder = None
    arm.get_observation = MagicMock(return_value=_pose(5))
    arm.send_action = MagicMock(side_effect=lambda action: action)
    robot = MagicMock(arm=arm)
    plan = prepare_move(robot, MoveSettings("cut3"), 1)
    with patch("lerobot.robots.fencing_arm.fencing_arm.time.sleep"):
        arm.play_recording("cut3", fps=40)
    commands = [call.args[0] for call in arm.send_action.call_args_list]
    assert commands[16] == pytest.approx(_pose(9))
    assert commands[25][joint] == pytest.approx((14.25 + 90) / 2)
    assert all(command[joint] == 90 for command in commands[34:])
    assert commands[-1] == arm.motion_endpoint("cut3") == _pose(15) | {joint: 90}
    for i, command in enumerate(commands):
        assert command == pytest.approx(plan.sample({}, i / 40))
    assert store.load_recording("cut3").samples == samples


@pytest.mark.parametrize(
    "spec",
    [{}, {"target_deg": True}, {"target_deg": 90, "end_fraction": 0}, {"target_deg": 90, "easing": "bad"}],
)
def test_invalid_joint_target(tmp_path, spec):
    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    store.save_recording("cut4", 30, [{"time_s": t, "positions": _pose()} for t in (0, 1)])
    data = json.loads(store.path.read_text())
    data["recordings"]["cut4"]["joint_targets"] = {"elbow_roll.pos": spec}
    store.path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="joint_targets"):
        store.load_recording("cut4")


def test_delayed_target_after_smoothing(tmp_path):
    from unittest.mock import MagicMock

    from lerobot.robots.fencing_arm import FencingArm
    from lerobot.robots.fencing_robot.session import MoveSettings, prepare_move

    store = FencingArmPoseStore(tmp_path / "arm.json", "motor_degrees", 2.0)
    joint = "elbow_roll.pos"
    store.save_recording("cut4", 1, [{"time_s": t, "positions": _pose(10 * t)} for t in (0, 1, 2)])
    data = json.loads(store.path.read_text())
    data["recordings"]["cut4"].update(
        smoothing_window=3,
        trim_end_s=1,
        joint_delays_s={joint: 0.5},
        joint_targets={joint: {"target_deg": 90, "end_fraction": 0.75}},
    )
    store.path.write_text(json.dumps(data))
    arm = FencingArm.__new__(FencingArm)
    arm.pose_store = store
    plan = prepare_move(MagicMock(arm=arm), MoveSettings("cut4"), 1)
    assert plan.duration_s == 1.5
    assert plan.sample({}, 0.5)[joint] == 8
    assert plan.sample({}, 1.0)[joint] < 90
    assert plan.sample({}, 1.25)[joint] == 90
    assert plan.sample({}, 1.5)[joint] == 90

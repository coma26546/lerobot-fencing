"""Quiet-tail detection without hardware or changes to saved source samples."""

import unittest
import json
import tempfile
from pathlib import Path
from dataclasses import replace

from lerobot.robots.fencing_arm.poses import (
    FENCING_ARM_JOINT_KEYS, FencingArmPoseStore, JointTarget, RecordedMotion,
)


class CutTailTests(unittest.TestCase):
    def test_quiet_start_and_internal_pause(self):
        store = FencingArmPoseStore(None, "motor_degrees", 2)
        r = self.recording([0, 0.1, 0, 0.1, 0, 10, 20, 20, 20, 20])
        result = store._trim_cut_tail(r, {}, leading=True)
        self.assertAlmostEqual(result.trim_start_s, 0.35)
        self.assertEqual(result.trim_end_s, 0)
        moving = self.recording([0, 10, 20, 20, 20, 20, 30])
        self.assertIs(store._trim_cut_tail(moving, {}, leading=True), moving)

    def test_global_defaults_and_per_recording_disable(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FencingArmPoseStore(Path(directory) / "poses.json", "motor_degrees", 2)
            r = self.recording([0, 0, 0, 0, 0, 10, 20, 20, 20, 20, 20])
            store.save_recording("cut3", 10, r.samples)
            data = store._read()
            data["cut_start"] = {}
            data["cut_tail"] = {}
            store._write(data)
            result = store.load_recording("cut3")
            self.assertGreater(result.trim_start_s, 0)
            self.assertGreater(result.trim_end_s, 0)
            data["recordings"]["cut3"]["cut_start"] = False
            data["recordings"]["cut3"]["cut_tail"] = False
            store._write(data)
            result = store.load_recording("cut3")
            self.assertEqual((result.trim_start_s, result.trim_end_s), (0, 0))

    def recording(self, values):
        return RecordedMotion(
            sample_fps=10, trim_start_s=0, trim_end_s=0, playback_speed=2,
            smoothing_window=1, joint_delays_s={}, samples=[
                {"time_s": i / 10, "positions": dict.fromkeys(FENCING_ARM_JOINT_KEYS, value)}
                for i, value in enumerate(values)
            ],
        )

    def trim(self, recording, settings=None):
        store = FencingArmPoseStore(None, "motor_degrees", 2)
        return store._trim_cut_tail(recording, {} if settings is None else settings)

    def test_quiet_suffix_trimmed_without_mutating_source(self):
        r = self.recording([0, 5, 10, 15, 20, 20.1, 19.9, 20, 20.1, 20])
        result = self.trim(r)
        self.assertGreater(result.trim_end_s, 0)
        self.assertEqual(r.trim_end_s, 0)
        self.assertEqual(result.playback_speed, 2)

    def test_pause_before_late_motion_is_not_trimmed(self):
        r = self.recording([0, 10, 10, 10, 10, 10, 10, 20, 30, 40])
        self.assertIs(self.trim(r), r)

    def test_late_joint_target_is_preserved(self):
        r = self.recording([0, 10, 20, 20, 20, 20, 20, 20, 20, 20])
        r = replace(r, joint_targets={
            "elbow_pitch.pos": JointTarget(50, 0.7, 1.0, "linear")})
        self.assertIs(self.trim(r), r)

    def test_invalid_settings_rejected(self):
        for settings in ({"quiet_s": 0}, {"max_motion_deg": -1}, {"keep_s": float('nan')}):
            with self.assertRaises(ValueError):
                self.trim(self.recording([0, 10]), settings)

    def test_disabled_is_unchanged(self):
        r = self.recording([0, 10])
        self.assertIs(self.trim(r, False), r)

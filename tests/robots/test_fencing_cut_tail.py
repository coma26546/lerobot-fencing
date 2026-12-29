"""Quiet-tail detection without hardware or changes to saved source samples."""

import unittest
from dataclasses import replace

from lerobot.robots.fencing_arm.poses import (
    FENCING_ARM_JOINT_KEYS, FencingArmPoseStore, JointTarget, RecordedMotion,
)


class CutTailTests(unittest.TestCase):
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

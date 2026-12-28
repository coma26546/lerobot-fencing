"""Hardware-free checks for resting before releasing the fencing arm."""

import csv
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lerobot.robots.fencing_arm.telemetry import FencingArmTelemetryRecorder
from lerobot.scripts import lerobot_fencing_arm_poses as scripts


class RestShutdownTests(unittest.TestCase):
    def test_telemetry_can_capture_only_the_selected_motor(self):
        bus = MagicMock()
        bus.sync_read.side_effect = [
            {"elbow_pitch": 12.0},
            {"elbow_pitch": 3},
            {"elbow_pitch": 120},
            {"elbow_pitch": -4},
            {"elbow_pitch": 25},
            {"elbow_pitch": 40},
        ]
        positions = {
            "shoulder_yaw.pos": 0.0,
            "shoulder_pitch.pos": 0.0,
            "elbow_pitch.pos": 0.0,
            "elbow_roll.pos": 0.0,
            "wrist_pitch.pos": 0.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            recorder = FencingArmTelemetryRecorder(
                Path(directory), sample_fps=10, motor_name="elbow_pitch"
            )
            recorder.capture(bus, positions)
            recorder.close()

            with recorder.csv_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["motor"], "elbow_pitch")
        self.assertEqual(rows[0]["goal_position_deg"], "12.0")
        self.assertEqual(rows[0]["current_raw"], "-4")
        self.assertTrue(all(call.args[1] == "elbow_pitch" for call in bus.sync_read.call_args_list))

    def test_motor_protection_report_reads_raw_registers_for_selected_motor(self):
        bus = MagicMock()
        bus.sync_read.side_effect = [
            {"elbow_pitch": 1000},
            {"elbow_pitch": 250},
            {"elbow_pitch": 1000},
        ]
        with tempfile.TemporaryDirectory() as directory:
            recorder = FencingArmTelemetryRecorder(Path(directory), motor_name="elbow_pitch")
            with patch("builtins.print") as output:
                recorder.print_motor_protection(bus)
            recorder.close()

        self.assertIn("elbow_pitch", " ".join(str(call.args[0]) for call in output.call_args_list))
        self.assertEqual(
            [call.args[0] for call in bus.sync_read.call_args_list],
            ["Max_Torque_Limit", "Protection_Current", "Torque_Limit"],
        )
        self.assertTrue(all(call.args[1] == "elbow_pitch" for call in bus.sync_read.call_args_list))
        self.assertTrue(all(call.kwargs == {"normalize": False} for call in bus.sync_read.call_args_list))

    def test_diagnostic_summary_uses_magnitudes_and_reports_missing_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = FencingArmTelemetryRecorder(Path(directory))
            for current, load in [(-10, -20), (30, 40)]:
                recorder.writer.writerow({
                    "motor": "shoulder_yaw", "current_raw": current,
                    "torque_load_percent": load,
                })
            with patch("builtins.print") as output:
                recorder.print_summary()
            lines = [str(call.args[0]) for call in output.call_args_list]
            row = next(line for line in lines if line.startswith("shoulder_yaw"))
            self.assertEqual(row.split()[1:], ["20.00", "30.00", "0.130", "0.195", "30.00", "40.00"])
            self.assertFalse(any("Samples" in line for line in lines))
            self.assertTrue(any("No samples" in line for line in lines))

    def setUp(self):
        self.arm = MagicMock()
        self.arm.pose_store.has_recording.return_value = True
        self.arm.pose_store.load_recording.return_value.start_positions = None
        self.config = scripts.RunPoseConfig(
            robot=scripts.FencingArmConfig(port_1="bus1", port_2="bus2", id="test"),
            pose="cut5",
            confirm_each_move=False,
            hold_at_target=False,
        )

    def run_pose(self):
        with patch.object(scripts, "FencingArm", return_value=self.arm):
            scripts._run_pose(self.config)

    def test_normal_completion_lowers_before_disconnect(self):
        self.run_pose()
        calls = [entry[0] for entry in self.arm.mock_calls]
        self.assertLess(calls.index("play_recording"), calls.index("move_to_rest"))
        self.assertLess(calls.index("move_to_rest"), calls.index("disconnect"))

    def test_countdown_waits_after_confirmation_before_action(self):
        self.config.countdown = 3
        self.config.confirm_each_move = True
        events = []
        self.arm.move_to_pose.side_effect = lambda *a, **kw: events.append("standby")
        self.arm.play_recording.side_effect = lambda *a, **kw: events.append("action")
        with patch("builtins.input", side_effect=lambda *a: events.append("confirm")), patch.object(
            scripts.time, "sleep", side_effect=lambda seconds: events.append(seconds)
        ):
            self.run_pose()
        self.assertEqual(events, ["confirm", "standby", "confirm", 1, 1, 1, "action"])

    def test_negative_countdown_prevents_connection(self):
        self.config.countdown = -1
        with self.assertRaisesRegex(ValueError, "countdown"):
            self.run_pose()
        self.arm.connect_passive.assert_not_called()

    def test_missing_rest_prevents_connection(self):
        self.arm.pose_store.load.side_effect = ValueError("Missing rest")
        with self.assertRaises(ValueError):
            self.run_pose()
        self.arm.connect_passive.assert_not_called()

    def test_interrupt_does_not_command_rest(self):
        self.arm.play_recording.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_pose()
        self.arm.move_to_rest.assert_not_called()
        self.arm.disconnect.assert_called_once()

    def test_rest_failure_still_disconnects(self):
        self.arm.move_to_rest.side_effect = TimeoutError("Rest unreachable")
        with self.assertRaises(TimeoutError):
            self.run_pose()
        self.arm.disconnect.assert_called_once()

    def test_record_rest_is_single_pose(self):
        config = scripts.RecordPoseConfig(robot=self.config.robot, pose="rest")
        with patch.object(scripts, "FencingArm", return_value=self.arm), patch("builtins.input"):
            inspect.unwrap(scripts.record_pose)(config)
        self.arm.record_pose.assert_called_once_with("rest")
        self.arm.pose_store.save_motion.assert_not_called()

    def test_console_quit_lowers_before_disconnect(self):
        config = scripts.MoveConsoleConfig(robot=self.config.robot)
        with patch.object(scripts, "FencingArm", return_value=self.arm), patch(
            "builtins.input", side_effect=["", "q"]
        ):
            inspect.unwrap(scripts.move_console)(config)
        calls = [entry[0] for entry in self.arm.mock_calls]
        self.assertLess(calls.index("move_to_rest"), calls.index("disconnect"))

    def test_console_missing_riposte_retries_without_returning(self):
        config = scripts.MoveConsoleConfig(robot=self.config.robot, action_delay_s=1)
        store = self.arm.pose_store
        store.has_recording.side_effect = {"parry4", "parry4_to_cut5"}.__contains__
        store.has_motion.return_value = False
        store.names.return_value = []
        with (
            patch.object(scripts, "FencingArm", return_value=self.arm),
            patch("builtins.input", side_effect=["", "4", "2", "1", "", "q"]),
            patch("builtins.print") as output,
            patch.object(scripts.time, "sleep") as delay,
        ):
            inspect.unwrap(scripts.move_console)(config)
        output.assert_any_call("Move not programmed: parry4_to_cut4")
        self.assertEqual(delay.call_count, 2)
        moves = [
            args[0] for method, args, _ in self.arm.mock_calls if method in {"play_recording", "move_to_pose"}
        ]
        self.assertEqual(moves, ["enguard", "parry4", "parry4_to_cut5", "enguard"])

    def test_console_enter_skips_riposte(self):
        config = scripts.MoveConsoleConfig(robot=self.config.robot)
        with (
            patch.object(scripts, "FencingArm", return_value=self.arm),
            patch("builtins.input", side_effect=["", "parry3", "", "q"]),
        ):
            inspect.unwrap(scripts.move_console)(config)
        self.arm.play_recording.assert_called_once_with("parry3", fps=config.fps, max_step=config.max_step)
        self.assertEqual(self.arm.move_to_pose.call_count, 2)

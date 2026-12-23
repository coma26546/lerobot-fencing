# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""Collect labeled blade contacts while the arm holds a fixed endpoint."""

import csv
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

import draccus

from lerobot.robots.fencing_arm import FencingArm, FencingArmConfig, FencingArmTelemetryRecorder
from lerobot.robots.fencing_arm.telemetry import MOTOR_NAMES
from lerobot.utils.utils import init_logging

CHANNELS = {
    "current_raw": "current(raw)",
    "torque_load_percent": "load(%)",
    "velocity_raw": "velocity(raw)",
    "position_error_deg": "error(deg)",
}


@dataclass
class ContactTestConfig:
    robot: FencingArmConfig
    name: str
    pose: str = "parry4"
    trials: int = 5
    baseline_s: float = 4.0
    trial_s: float = 3.0
    sample_fps: float = 100.0
    output_dir: Path = Path("outputs/fencing_arm_contacts")


def _summary(path: Path, config: ContactTestConfig, boundaries: list[float]) -> str:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    times = [float(row["time_s"]) for row in rows if row["motor"] == MOTOR_NAMES[0]]
    windows = [
        [i for i, stamp in enumerate(times) if start <= stamp < end]
        for start, end in pairwise(boundaries)
    ]
    if any(len(window) < 2 for window in windows):
        raise ValueError(f"Too few samples in a window. Check the bus and increase durations. CSV: {path}")
    gaps = [b - a for a, b in pairwise(times)]
    lines = [
        "=== CONTACT TEST ===",
        f"{config.name} | {config.pose} | {len(times)} frames | "
        f"{len(gaps) / sum(gaps):.1f} Hz | longest gap {max(gaps) * 1000:.1f} ms",
        "Window starts (s), quiet then trials: " + " ".join(f"{t:.3f}" for t in boundaries[:-1]),
        "Peak absolute changes from quiet median. Each trial column includes all readings.",
        f"{'Motor':16} {'Signal':14} {'Median':>8} {'Quiet':>8}"
        + "".join(f"{i:>9}" for i in range(1, len(windows))),
    ]
    votes = [0] * len(times)
    for motor in MOTOR_NAMES:
        samples = [row for row in rows if row["motor"] == motor]
        for key, label in CHANNELS.items():
            values = [float(row[key]) for row in samples]
            center = median(values[i] for i in windows[0])
            changes = [abs(value - center) for value in values]
            indices = [max(window, key=changes.__getitem__) for window in windows]
            quiet = changes[indices[0]]
            lines.append(
                f"{motor:16} {label:14} {center:8.2f}"
                + "".join(f"{changes[i]:9.2f}" for i in indices)
            )
            for i, change in enumerate(changes):
                if change > quiet:
                    votes[i] += 1
    lines.append("Candidate time (s) and count of signals above quiet peak, uncalibrated:")
    candidates = [max(window, key=votes.__getitem__) for window in windows[1:]]
    lines.append(" ".join(f"{times[i]:.3f}({votes[i]})" if votes[i] else "none" for i in candidates))
    lines.append("=== END CONTACT TEST ===")
    return "\n".join(lines)


def _collect(
    arm: FencingArm, recorder: FencingArmTelemetryRecorder, config: ContactTestConfig
) -> list[float]:
    boundaries = []
    arm.telemetry_recorder = recorder
    try:
        for trial in range(config.trials + 1):
            duration = config.trial_s if trial else config.baseline_s
            cue = f"Trial {trial}/{config.trials} - ONE contact now" if trial else "Baseline - no contact"
            print(f"{cue} ({duration:g} s)", flush=True)
            start = time.monotonic()
            boundaries.append(start - recorder.started_at)
            while time.monotonic() < start + duration:
                if recorder.should_capture():
                    arm.get_observation()
                    if arm.wraparound_safety.is_latched:
                        raise RuntimeError("Encoder wraparound detected. Aborting contact test.")
                else:
                    time.sleep(max(0.0, min(recorder.next_sample_at, start + duration) - time.monotonic()))
        boundaries.append(time.monotonic() - recorder.started_at)
        return boundaries
    finally:
        arm.telemetry_recorder = None
        recorder.close()


def run(config: ContactTestConfig) -> None:
    if not config.robot.id or not config.robot.use_degrees:
        raise ValueError("Provide --robot.id and use degree coordinates for telemetry.")
    if not config.name.strip() or not config.name.isprintable():
        raise ValueError("Provide a printable, nonempty --name.")
    if config.trials < 1 or any(
        not math.isfinite(v) or v <= 0 for v in (config.baseline_s, config.trial_s, config.sample_fps)
    ):
        raise ValueError("Trials, durations and sample rate must be positive and finite.")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", config.name.strip())[:64]
    directory = config.output_dir / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{slug}"
    arm = FencingArm(config.robot)
    arm.pose_store.load("rest")
    target = arm.motion_endpoint(config.pose)
    directory.mkdir(parents=True)
    print(f"Output: {directory}")
    arm.connect_passive()
    try:
        input(f"Clear the direct path to {config.pose!r}. ENTER to move, Ctrl+C to cancel.")
        arm.prepare_for_motion()
        arm.move_to_pose(config.pose, target=target, max_step=1.0, fps=30.0, timeout_s=60, tolerance=2)
        input(f"Holding {config.pose}. ENTER when ready for {config.trials} trials of {config.name!r}.")
        print("Settling for 2 seconds. Keep the blade untouched.", flush=True)
        time.sleep(2)
        recorder = FencingArmTelemetryRecorder(directory, config.sample_fps)
        boundaries = _collect(arm, recorder, config)
        input("STOP contact. Clear the workspace and press ENTER to lower to rest.")
        arm.move_to_rest()
    finally:
        arm.disconnect()
    summary = _summary(recorder.csv_path, config, boundaries)
    print(summary)
    (directory / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    recorder.render_graphs()
    print(f"Saved summary, telemetry CSV and graphs in {directory}")


@draccus.wrap()
def main(config: ContactTestConfig) -> None:
    init_logging()
    run(config)


if __name__ == "__main__":
    main()

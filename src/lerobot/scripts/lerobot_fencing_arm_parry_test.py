# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""One parry 4 contact trial with operator-confirmed riposte playback."""

import math
import time
from dataclasses import dataclass
from statistics import median

import draccus

from lerobot.robots.fencing_arm import FencingArm, FencingArmConfig
from lerobot.utils.utils import init_logging

PARRY = "parry4"
RIPOSTE = "parry4_to_cut5"


@dataclass
class ParryTestConfig:
    robot: FencingArmConfig
    threshold: float = 50.0


def _read_current(arm: FencingArm) -> float:
    arm.get_observation()
    if arm.wraparound_safety.is_latched:
        raise RuntimeError("Encoder wraparound detected. Aborting trial.")
    value = float(arm.bus.sync_read("Present_Current", "shoulder_yaw", normalize=False)["shoulder_yaw"])
    if not math.isfinite(value):
        raise ValueError("Invalid shoulder yaw current")
    return value


def _wait_for_contact(arm: FencingArm, threshold: float) -> None:
    print("Keep the blade untouched for settling and baseline measurement.", flush=True)
    time.sleep(2)
    samples = []
    start = time.monotonic()
    while time.monotonic() - start < 4:
        tick = time.monotonic()
        samples.append(_read_current(arm))
        time.sleep(max(0, tick + 0.01 - time.monotonic()))
    if len(samples) < 2:
        raise RuntimeError("Too few baseline samples")
    baseline = median(samples)
    quiet = max(abs(value - baseline) for value in samples)
    print(f"Shoulder yaw raw current: median={baseline:g}, quiet deviation={quiet:g}")
    if quiet >= threshold:
        raise ValueError("Baseline crossed the threshold. Check the arm and repeat without contact.")
    print(f"ARMED | deviation >= {threshold:g} | no timeout | Ctrl+C cancels detection", flush=True)
    start = time.monotonic()
    report_at = start + 1
    peak = 0.0
    while True:
        tick = time.monotonic()
        current = _read_current(arm)
        delta = abs(current - baseline)
        if delta >= threshold:
            print(f"CONTACT at {tick - start:.3f}s | current={current:g} | deviation={delta:g}", flush=True)
            return
        peak = max(peak, delta)
        if tick >= report_at:
            if peak > quiet:
                print(f"{tick - start:.1f}s | below threshold | peak deviation={peak:g}", flush=True)
            peak = 0.0
            report_at = tick + 1
        time.sleep(max(0, tick + 0.01 - time.monotonic()))


def run(config: ParryTestConfig) -> None:
    if not config.robot.id or not config.robot.use_degrees:
        raise ValueError("Provide --robot.id and use degree coordinates.")
    if not math.isfinite(config.threshold) or config.threshold <= 0:
        raise ValueError("Threshold must be finite and positive.")
    arm = FencingArm(config.robot)
    arm.pose_store.load("rest")
    target = arm.motion_endpoint(PARRY)
    recording = arm.pose_store.load_recording(RIPOSTE)
    if recording.start_positions is not None and any(
        abs(target[key] - value) > 2 for key, value in recording.start_positions.items()
    ):
        raise ValueError("Saved riposte start differs from parry4 by over 2 degrees. Check the recordings.")
    arm.connect_passive()
    try:
        input("Clear the direct path to parry4. ENTER to move, Ctrl+C to abort.")
        arm.prepare_for_motion()
        arm.move_to_pose(PARRY, target=target, max_step=1.0, fps=30, timeout_s=60, tolerance=2)
        try:
            _wait_for_contact(arm, config.threshold)
        except KeyboardInterrupt:
            print("Detection cancelled. Skipping playback.")
        else:
            choice = input(f"Holding parry4. Clear the area. Type replay to run {RIPOSTE}, ENTER to skip: ")
            if choice.strip() == "replay":
                _read_current(arm)
                arm.play_recording(RIPOSTE, fps=30, max_step=10)
        input("Clear the path and press ENTER to lower to rest.")
        arm.move_to_rest()
    finally:
        arm.disconnect()


@draccus.wrap()
def main(config: ParryTestConfig) -> None:
    init_logging()
    run(config)


if __name__ == "__main__":
    main()

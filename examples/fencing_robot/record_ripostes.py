"""Guide hand recording of missing or derived ripostes on the fencing Pi."""

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

ARM_ID = "fencing_arm_01"
POSE_FILE = HF_LEROBOT_CALIBRATION / "robots" / "fencing_arm" / "poses" / f"{ARM_ID}.json"


def pending(data: dict) -> list[tuple[str, str, str]]:
    recordings = data.get("recordings", {})
    saved = set(data["poses"]) | set(data.get("motions", {})) | set(recordings)
    result = []
    for parry in ("parry4", "parry3", "parry5"):
        if parry not in saved:
            print(f"Skipping {parry}: starting move not programmed.")
            continue
        for cut in ("cut3", "cut4", "cut5"):
            name = f"{parry}_to_{cut}"
            if name not in saved:
                result.append((parry, name, "new"))
            elif "derived_from" in recordings.get(name, {}):
                result.append((parry, name, "replace derived"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show pending moves without connecting.")
    args = parser.parse_args()
    if not POSE_FILE.is_file():
        parser.error(f"Missing arm pose file: {POSE_FILE}")
    with POSE_FILE.open(encoding="utf-8") as file:
        moves = pending(json.load(file))
    print(f"{len(moves)} ripostes to record")
    for _, name, reason in moves:
        print(f"  {name} ({reason})")
    if args.list or not moves:
        return

    backup = None
    for parry, name, reason in moves:
        choice = input(f"{name} ({reason}): ENTER to record, s to skip, q to quit: ").strip().lower()
        if choice == "q":
            break
        if choice:
            print(f"Skipped {name}")
            continue
        if backup is None:
            backup = POSE_FILE.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S_%f}.bak")
            shutil.copy2(POSE_FILE, backup)
            print(f"Backup: {backup}")
        # Isolate the recorder's stop-input thread so it cannot consume the next prompt.
        subprocess.run(
            [
                "lerobot-fencing-arm-record-motion",
                "--robot.port_1=/dev/ttyACM2",
                "--robot.port_2=/dev/ttyACM1",
                f"--robot.id={ARM_ID}",
                f"--start_from={parry}",
                f"--motion={name}",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()

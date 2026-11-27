"""Measure how Minecraft tick speed and camera sampling interact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

INSPECTION = {"senseStride": 5, "displayStride": 10, "clockFollowsServer": False}
TRAINING = {"senseStride": 5, "displayStride": 0, "clockFollowsServer": True}


def write_profile(path, settings):
    stream = NamedTemporaryFile(mode="w", dir=path.parent, prefix="capture-", delete=False)
    stage = Path(stream.name)
    try:
        with stream:
            json.dump(settings, stream)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def measure(observer, camera, seconds):
    from .minecraft_residents import read

    before = read(observer)["tick"]
    prior_frame = read(camera)["frame"]
    beginning = monotonic()
    stamps = []
    while monotonic() - beginning < seconds:
        sensed = read(camera)
        if sensed["frame"] != prior_frame:
            prior_frame = sensed["frame"]
            stamps.append(sensed["world_tick"])
        sleep(0.015)
    elapsed = monotonic() - beginning
    game_ticks = read(observer)["tick"] - before
    return {"game_ticks_per_second": round(game_ticks / elapsed, 2),
            "camera_frames_per_second": round(len(stamps) / elapsed, 2),
            "game_ticks_per_frame": round(game_ticks / len(stamps), 2) if stamps else None,
            "camera_world_ticks": [min(stamps), max(stamps)] if stamps else []}


def main():
    from .minecraft_residents import read, submit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    home = args.server / "config/hearth"
    camera = args.client / "config/hearth-agent"
    observer = home / "observer.json"
    sense = camera / "sense.json"
    profile = camera / "capture.json"
    selected = read(profile) if profile.is_file() else None
    before = read(observer)
    if not before.get("ember"):
        parser.error("A Minecraft learner client must be connected before measuring")
    scores = []
    try:
        submit(home,{"operation":"play"},prefix="clock")
        profiles = (("inspect", 20, INSPECTION), ("accelerated", 80, INSPECTION),
                    ("training", 80, {**INSPECTION, "senseStride": 2, "displayStride": 0}),
                    ("matched_clock", 80, TRAINING))
        for name, rate, settings in profiles:
            submit(home, {"operation": "rate", "rate": rate}, prefix="clock")
            write_profile(profile, settings)
            sleep(2)
            speeds = measure(observer, sense, args.seconds)
            score = {"profile": name, "requested_ticks": rate, "sense_stride": settings["senseStride"],
                     "display_stride": settings["displayStride"], "clock_follows_server": settings["clockFollowsServer"],
                     **speeds}
            scores.append(score)
            print(json.dumps(score),flush=True)
    finally:
        submit(home, {"operation": "rate", "rate": before.get("tick_rate", 20)}, prefix="clock")
        if before["paused"]:
            submit(home, {"operation": "pause"}, prefix="clock")
        write_profile(profile, selected if selected is not None else INSPECTION)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(scores,indent=2)+"\n")


if __name__=="__main__":
    main()

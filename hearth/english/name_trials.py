"""Check whether a newly heard name follows a spool through a concealed rearrangement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from hearth.embodied.world import RAYS
from .delivery_body import load_carry_body
from .delivery_dialogue import TRAY_COLORS
from .delivery_mind import load_delivery_mind
from .delivery_training import load_writer
from .hearing_stream import HISTORY_TICKS, TICK_SAMPLES, read_wave
from .name_control import NamingControl
from .name_hearing import load_name_hearing
from .name_lessons import HANDOVER, NAMING, TEST_FORMS
from .name_sight import QuietNaming, load_name_sight
from .speak import hear_caregiver
from .stream_experience import load_stream


FIRST, SECOND, BLIND, REQUEST = 3, 41, 91, 130
CASES = ("ordinary", "reversed_teaching", "saved_memory", "without_lamp", "other_name")


class RecordedTutor:
    def __init__(self, args):
        self.names = json.loads(args.names.read_text())["assessment"]
        self.teacher = args.teacher_voice
        self.cache = {}

    def record(self, utterance: str, speed: int, voice: str) -> np.ndarray:
        key = (utterance, speed, voice)
        if key not in self.cache:
            self.cache[key] = read_wave(hear_caregiver(self.teacher, utterance.encode(), speed, voice=voice))
        return self.cache[key]

    def audio(self, world, rng, *, new_name: bool):
        lessons, query = [[], []], []
        for i in range(world.count):
            words = rng.choice(self.names, size=3, replace=False)
            tray = TRAY_COLORS[world.wanted_tray[i]]
            for k in range(2):
                line = rng.choice(TEST_FORMS[NAMING]).format(name=words[k])
                voice = ("en-us+f2", "en-us", "en-us+m3")[rng.integers(3)]
                sound = self.record(line, int(rng.integers(151, 174)), voice)
                if k == 1 and SECOND + len(sound) / TICK_SAMPLES + HISTORY_TICKS >= REQUEST:
                    raise ValueError("A naming turn would still be in the microphone at retrieval")
                lessons[k].append(sound)
            word = words[2] if new_name else words[i % 2]
            prompt = rng.choice(TEST_FORMS[HANDOVER]).format(name=word, tray=tray)
            query.append(self.record(prompt, int(rng.integers(150, 174)), "en-us+m3"))
        return lessons, query


@torch.inference_mode()
def experience(args, learner, mind, body, ear, sight, tutor, mode, device):
    rng = np.random.default_rng(args.seed + 5274)
    n = args.worlds
    world = QuietNaming(n, args.seed, decision_model=None, caregiver=None, quiet=True, after_drop=0)
    raw = torch.from_numpy(world.observe()).to(device)
    control = NamingControl(learner, mind, body, raw, ear, sight)
    lessons, request = tutor.audio(world, rng, new_name=mode == "other_name")
    targets = world.shown.copy()
    if mode == "reversed_teaching":
        targets = targets[:, ::-1].copy()
    wanted = targets[np.arange(n), np.arange(n) % 2]
    wanted_tray = world.wanted_tray.copy()
    start = world.centers.copy()
    finished = np.zeros(n, dtype=bool)
    named = finished.copy()
    early = finished.copy()
    first_pickup = np.full(n, -1, dtype=int)
    placed = np.full(n, -1, dtype=int)
    tray = np.full(n, -1, dtype=int)
    trace_sizes = np.zeros(n, dtype=int)
    with TemporaryDirectory() as directory:
        for tick in range(241):
            if tick in (FIRST, SECOND):
                k = int(tick == SECOND)
                for row, voice in enumerate(lessons[k]):
                    if mode != "without_lamp":
                        world.show(row, targets[row, k])
                    world.mara_voice[row].enqueue(voice)
            if tick == BLIND:
                world.rearrange(np.ones(n, dtype=bool))
            if tick == REQUEST - 2 and mode == "saved_memory":
                written = Path(directory) / "name-memory.pt"
                control.names.save(written)
                control = NamingControl(learner, mind, body, raw, ear, sight, memory_path=written)
            if tick == REQUEST:
                trace_sizes = (control.names.observed > 0).sum(1).cpu().numpy()
                for row, sound in enumerate(request):
                    world.mara_voice[row].enqueue(sound)
            pressure = torch.from_numpy(np.stack([mic.history for mic in world.microphones])).to(device)
            detail = torch.from_numpy(world.detail_view()).to(device) if sight.samples > RAYS else None
            drives, _, _, _ = control.act(raw, pressure, camera=detail)
            if tick >= REQUEST:
                named |= control.using_name.cpu().numpy() & ~finished
            samples, _, audit = world.step(drives.cpu().numpy())
            raw = torch.from_numpy(samples).to(device)
            grasped = (first_pickup < 0) & (world.just_picked >= 0) & ~finished
            first_pickup[grasped] = world.just_picked[grasped]
            early |= grasped & (tick < REQUEST)
            arrived = (placed < 0) & (world.placed_spool >= 0) & ~finished
            placed[arrived], tray[arrived] = world.placed_spool[arrived], world.placed_tray[arrived]
            finished |= audit["done"]
    followed = (first_pickup == wanted)
    correct = (placed == wanted) & (tray == wanted_tray)
    moved = (abs(world.rearrangement - start) > 0.2).sum(1) == world.fitting_count
    return {"episodes": n, "rearranged_all_spools": int(moved.sum()), "retained_two_or_more": int((trace_sizes >= 2).sum()),
            "acted_on_name": int(named.sum()), "picked_before_request": int(early.sum()), "picked_any": int((first_pickup >= 0).sum()),
            "first_picked_requested_spool": int(followed.sum()), "delivered_requested_spool_and_tray": int(correct.sum())}, followed, correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ear", type=Path, required=True)
    parser.add_argument("--mind", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--name-hearing", type=Path, required=True)
    parser.add_argument("--name-sight", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=72)
    parser.add_argument("--seed", type=int, default=8148652)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("Choose a positive number of encounters")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_stream(args.ear, device)
    mind, stored = load_delivery_mind(args.mind, device)
    load_writer(learner, stored)
    motor = load_carry_body(args.body, device)
    ear = load_name_hearing(args.name_hearing, device)
    sight = load_name_sight(args.name_sight, device)
    tutor = RecordedTutor(args)
    scores, actions, deliveries = {}, {}, {}
    for case in CASES:
        scores[case], actions[case], deliveries[case] = experience(args, learner, mind, motor, ear, sight, tutor, case, device)
        print(case, scores[case], flush=True)
    scores["paired"] = {"episodes": args.worlds,
                        "changed_first_pickup_after_swapping_demonstrations": int((actions["ordinary"] & actions["reversed_teaching"]).sum()),
                        "changed_delivered_spool_after_swapping_demonstrations": int((deliveries["ordinary"] & deliveries["reversed_teaching"]).sum())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print("paired", scores["paired"], flush=True)


if __name__ == "__main__":
    main()

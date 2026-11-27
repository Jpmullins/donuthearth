"""Ask the same question after two different observable handovers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from hearth.embodied.world import HEARING_END
from .air import CaregiverEar
from .delivery_body import QuietDelivery, load_carry_body
from .delivery_control import DeliveryControl
from .delivery_dialogue import SPOOL_COLORS, TRAY_COLORS
from .delivery_mind import load_delivery_mind
from .delivery_training import load_writer
from .delivery_trials import FreshMara
from .name_world import lamp_reflections
from .stream_experience import load_stream
from .voice import load_voice


@torch.inference_mode()
def report(args, learner, mind, body, voice, independent, mentor, switched, device):
    room = QuietDelivery(args.worlds, args.seed, quiet=True, after_drop=92, decision_model=None, caregiver=None,
                         recognize=independent.hear)
    rows = np.arange(room.count)
    factual = room.fault_site.copy()
    destination = room.wanted_tray.copy()
    if switched:
        factual = (factual + 1) % room.fitting_count
        destination ^= 1
    lamps = np.column_stack((room.centers[rows, factual], room.trays[rows, destination]))
    traits = [room.sizes.copy(), room.colors.copy()]
    rng = np.random.default_rng(args.seed + 44627)
    clips = [mentor.sound(rng.choice(mentor.lesson["ask_tray" if i % 2 else "ask_spool"]).encode(), 166)
             for i in rows]
    frames = room.observe()
    seen = torch.from_numpy(frames).to(device)
    ember = DeliveryControl(learner, mind, body, seen)
    motor = body.start(room.count)
    earlier = torch.full((room.count, 5), -1, dtype=torch.long, device=device)
    landed = np.full(room.count, -1, dtype=int)
    settled = np.zeros(room.count, dtype=bool)
    true_names = [set() for _ in rows]
    generated = [b""] * room.count
    heard = [""] * room.count
    cache = {}
    for _ in range(186):
        listen = torch.from_numpy(np.stack([ear.history for ear in room.microphones])).to(device)
        busy = torch.tensor([mouth.speaking for mouth in room.ember_voice], device=device)
        for i in np.flatnonzero((landed >= 0) & (room.clock == landed + 12)):
            room.mara_voice[i].enqueue(clips[i])
        _, words, _, _ = ember.act(seen, listen, busy)
        for i, line in enumerate(words):
            if line and landed[i] >= 0 and not generated[i]:
                generated[i] = line
                if line not in cache:
                    cache[line] = voice.express([line])[0]
                room.speak(i, cache[line])
        targets = lamp_reflections(room, lamps, frames)
        targets[landed >= 0] = 0
        earlier, motor = body.carry(seen, torch.from_numpy(targets).to(device), earlier, motor)
        frames, _, _ = room.step(earlier.cpu().numpy())
        seen = torch.from_numpy(frames).to(device)
        new = (landed < 0) & (frames[:, HEARING_END] > 0.9)
        landed[new] = room.clock
        for i in np.flatnonzero(new):
            picked = room.placed_spool[i]
            settled[i] = picked == factual[i] and room.placed_tray[i] == destination[i]
            if i % 2:
                true_names[i] = {TRAY_COLORS[room.placed_tray[i]]}
            else:
                true_names[i] = {("small", "large")[traits[0][i, picked]], SPOOL_COLORS[traits[1][i, picked]]}
        for i in np.flatnonzero(landed >= 0):
            if room.latest[i]:
                heard[i] = room.latest[i]
        if all(generated) and not any(mouth.speaking for mouth in room.ember_voice):
            break
    accurate, composed = (np.zeros(room.count, dtype=bool) for _ in range(2))
    for i in rows:
        aliases = {"little": "small", "big": "large"}
        topics = set(TRAY_COLORS if i % 2 else ("small", "large", *SPOOL_COLORS))
        for ledger, phrase in ((accurate, heard[i]), (composed, generated[i].decode(errors="replace"))):
            words = {aliases.get(word, word) for word in re.findall(r"[a-z]+", phrase.casefold())}
            ledger[i] = bool(true_names[i]) and (words & topics == true_names[i])
    result = {"landed": int((landed >= 0).sum()), "carried_as_shown": int(settled.sum()),
              "replied": sum(bool(reply) for reply in generated), "accurate_composed_answer": int(composed.sum()),
              "accurate_heard_answer": int(accurate.sum()),
              "examples": [{"event": sorted(true_names[i]), "composed": generated[i].decode(errors="replace"),
                            "heard": heard[i]} for i in rows[:12]]}
    return result, accurate, true_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ear", "mind", "body", "voice", "lesson", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--worlds", type=int, default=96)
    parser.add_argument("--seed", type=int, default=57019329)
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("Choose a positive number of encounters")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_stream(args.ear, device)
    mind, stored = load_delivery_mind(args.mind, device)
    load_writer(learner, stored)
    body, voice = load_carry_body(args.body, device), load_voice(args.voice, device)
    listener = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
    mentor = FreshMara(args)
    normal, right, first = report(args, learner, mind, body, voice, listener, mentor, False, device)
    swap, changed, second = report(args, learner, mind, body, voice, listener, mentor, True, device)
    difference = np.asarray([bool(a and b and a != b) for a, b in zip(first, second, strict=True)])
    result = {"pairs": args.worlds, "ordinary": normal, "changed": swap,
              "both_answers_correct_with_different_outcomes": int((right & changed & difference).sum())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({key: {k: v for k, v in val.items() if k != "examples"} if isinstance(val, dict) else val
           for key, val in result.items()}, flush=True)


if __name__ == "__main__":
    main()

"""Score the path from heard English through carrying to a physically witnessed report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from .air import CaregiverEar
from .delivery_body import QuietDelivery, load_carry_body
from .delivery_control import DeliveryControl
from .delivery_dialogue import SPOOL_COLORS, TRAY_COLORS, render
from .delivery_mind import load_delivery_mind
from .delivery_training import load_writer
from .hearing_stream import read_wave
from .inventory import SIZES
from .speak import hear_caregiver
from .stream_experience import load_stream
from .voice import load_voice


CASES = ("whole_order", "other_tray", "other_spool", "two_turns", "silent", "side_conversation")


class FreshMara:
    def __init__(self, args) -> None:
        self.lesson = json.loads(args.lesson.read_text())
        self.synth = args.teacher_voice
        self.voices = {}

    def sound(self, line: bytes, speed: int) -> np.ndarray:
        key = (line, speed)
        if key not in self.voices:
            self.voices[key] = read_wave(hear_caregiver(self.synth, line, speed, voice="en-us+m3"))
        return self.voices[key]

    def prepare(self, room, rng, case):
        wanted = room.fault_site.copy()
        destination = room.wanted_tray.copy()
        utterances = [[], [], [], []]
        for i, site in enumerate(wanted):
            forms = [rng.choice(self.lesson[name]) for name in ("deliver", "pick_up", "put_down", "ask_spool", "ask_tray", "talk")]
            speed = int(rng.integers(149, 175))
            if case == "other_tray":
                destination[i] ^= 1
            if case == "other_spool":
                site = (site + 1) % room.fitting_count
                wanted[i] = site
            size, color = room.sizes[i, site], room.colors[i, site]
            tray = destination[i]
            if case == "silent":
                line = b""
            elif case == "side_conversation":
                line = render(forms[5])
            else:
                line = render(forms[int(case == "two_turns")], size, color, tray)
            utterances[0].append(self.sound(line, speed) if line else np.zeros(0, dtype=np.float32))
            utterances[1].append(self.sound(render(forms[2], size, color, tray), speed))
            for phrases, form in zip(utterances[2:], forms[3:5], strict=True):
                phrases.append(self.sound(render(form), speed))
        return wanted, destination, utterances


@torch.inference_mode()
def measure(learner, mind, body, mentor, voice, independent, args, case, device):
    rng = np.random.default_rng(args.seed + 70032)
    room = QuietDelivery(args.worlds, args.seed, quiet=True, held_pairs=True, after_drop=84, decision_model=None,
                         caregiver=None, recognize=independent.hear if independent else None)
    requested, tray, speech = mentor.prepare(room, rng, case)
    sensor = torch.from_numpy(room.observe()).to(device)
    control = DeliveryControl(learner, mind, body, sensor)
    place, item, pickup = (np.full(room.count, -1, dtype=int) for _ in range(3))
    clink = np.full(room.count, -1, dtype=int)
    listened = [""] * room.count
    report = [b""] * room.count
    answer_wav = {}
    for tick in range(187):
        if tick == 3 or (tick == 57 and case == "two_turns"):
            for mouth, clip in zip(room.mara_voice, speech[int(tick != 3)], strict=True):
                mouth.enqueue(clip)
        if independent and case == "whole_order":
            for i in np.flatnonzero((clink >= 0) & (tick == clink + 12)):
                # Which observation Mara asks for varies independently of the order and its outcome.
                room.mara_voice[i].enqueue(speech[2 + (i % 2)][i])
        pressure = torch.from_numpy(np.stack([ear.history for ear in room.microphones])).to(device)
        mouth_busy = torch.tensor([mouth.speaking for mouth in room.ember_voice], device=device) if independent else None
        drives, utterance, _, _ = control.act(sensor, pressure, mouth_busy)
        for i, said in enumerate(utterance):
            if said and independent and not report[i] and clink[i] >= 0:
                report[i] = said
                if said not in answer_wav:
                    answer_wav[said] = voice.express([said])[0]
                room.speak(i, answer_wav[said])
        senses, _, _ = room.step(drives.cpu().numpy())
        sensor = torch.from_numpy(senses).to(device)
        new_pickup = (room.just_picked >= 0) & (pickup < 0)
        pickup[new_pickup] = room.just_picked[new_pickup]
        delivered = (room.placed_at >= 0) & (clink < 0)
        clink[delivered] = room.placed_at[delivered]
        place[delivered], item[delivered] = room.placed_tray[delivered], room.placed_spool[delivered]
        for i in np.flatnonzero(clink >= 0):
            if room.latest[i]:
                listened[i] = room.latest[i]
    exact = (place == tray) & (item == requested)
    result = {"jobs": room.count, "picked_spool": int((pickup >= 0).sum()),
              "first_pickup_on_request": int((pickup == requested).sum()),
              "placed": int((place >= 0).sum()), "right_tray": int((place == tray).sum()),
              "completed_requested_delivery": int(exact.sum())}
    if independent and case == "whole_order":
        reset = QuietDelivery(room.count, args.seed, quiet=True, held_pairs=True, decision_model=None, caregiver=None)
        good = np.zeros(room.count, dtype=bool)
        for i, phrase in enumerate(listened):
            if clink[i] >= 0 and phrase:
                required = {TRAY_COLORS[place[i]]} if i % 2 else {SIZES[reset.sizes[i, item[i]]], SPOOL_COLORS[reset.colors[i, item[i]]]}
                vocabulary = set(re.findall(r"[a-z]+", phrase.casefold()))
                choices = set(TRAY_COLORS) if i % 2 else set(SIZES + SPOOL_COLORS)
                good[i] = required <= vocabulary and not vocabulary & (choices - required)
        result.update(replies=int(sum(bool(r) for r in report)), heard_by_mara=int(sum(bool(r) for r in listened)),
                      accurate_spoken_report=int(good.sum()), complete_with_spoken_report=int((good & exact).sum()),
                      examples=[{"spoken": report[i].decode("utf-8", errors="replace"), "heard": listened[i],
                                 "accurate": bool(good[i])} for i in np.flatnonzero(clink >= 0)[:14]])
    return result, exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ear", type=Path, required=True)
    parser.add_argument("--mind", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--seed", type=int, default=328473)
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_stream(args.ear, device)
    mind, saved = load_delivery_mind(args.mind, device)
    load_writer(learner, saved)
    body = load_carry_body(args.body, device)
    voice = load_voice(args.voice, device) if args.voice else None
    ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin") if voice else None
    mentor = FreshMara(args)
    scores, controls = {}, {}
    for case in CASES:
        scores[case], controls[case] = measure(learner, mind, body, mentor, voice, ear, args, case, device)
        print(case, scores[case], flush=True)
    scores["paired"] = {"trials": args.worlds, "both_destinations": int((controls["whole_order"] & controls["other_tray"]).sum()),
                        "both_spools": int((controls["whole_order"] & controls["other_spool"]).sum())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print("Paired commands", scores["paired"], flush=True)


if __name__ == "__main__":
    main()

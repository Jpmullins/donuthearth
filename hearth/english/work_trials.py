"""Test the complete path from Mara's sound to Ember's grip in physical workshops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.world import HEARING_END
from .experience import WIDTH
from .experience_data import HISTORY
from .followup_memory import Referent
from .hearing_stream import HISTORY_TICKS, TICK_SAMPLES, read_wave
from .speak import hear_caregiver
from .stream_experience import load_stream
from .survey_data import words
from .survey_world import SurveyRack
from .work_attention import WorkIntent, load_work_attention
from .work_body import load_work_body


CUE_TICK = 120
CASES = ("named", "different_name", "shared", "different_reference", "no_reference", "ordinary_talk", "silent",
         "release", "retarget")


class WorkingTrial(SurveyRack):
    def __init__(self, size, seed, *, no_tool: bool = False):
        self.no_tool = no_tool
        super().__init__(size, seed, held_out=True, releasable_hose=True, decision_model=object(), caregiver=None)

    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=bool)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            self.partner_site[mask] = self.fault_site[mask]
            self.pending_tool[mask] = -1 if self.no_tool else self.fault[mask]
            self.deadline[mask] = 257 if self.no_tool else 215
            for i in np.flatnonzero(mask):
                self.activities[i] = "work"


class HeldOutTurns:
    def __init__(self, args) -> None:
        self.teacher = args.teacher_voice
        self.dialogue = json.loads(args.work_held_out.read_text())
        self.leads = json.loads(args.earlier_held_out.read_text())["reference"]
        self.recorded = {}

    def waveform(self, phrase: bytes, speed: int) -> np.ndarray:
        key = phrase, speed
        if key not in self.recorded:
            self.recorded[key] = read_wave(hear_caregiver(self.teacher, phrase, speed, voice="en-us+m3"))
        return self.recorded[key]

    def scene(self, room: WorkingTrial, rng: np.random.Generator, case: str):
        clocks = {3: [], CUE_TICK: [], 174: []}
        selection = np.full(room.count, -1, dtype=np.int64)
        changed = np.full(room.count, -1, dtype=np.int64)
        for i in range(room.count):
            anchor = room.anchor_site[i]
            side = room.relative_side[i]
            site = room.fault_site[i]
            opposite = anchor - 2 * side + 1
            label = 2 * room.sizes[i, site] + room.colors[i, site]
            alternate = 2 * room.sizes[i, opposite] + room.colors[i, opposite]
            source = 2 * room.sizes[i, anchor] + room.colors[i, anchor]
            speed = int(rng.integers(151, 173))
            named, shared, release, talk = (rng.choice(self.dialogue[key]) for key in ("named", "shared", "release", "talk"))
            lead = rng.choice(self.leads)
            if case in ("named", "different_name", "release", "retarget"):
                picking = alternate if case == "different_name" else label
                clocks[CUE_TICK].append(self.waveform(words(named, picking), speed))
                selection[i] = opposite if case == "different_name" else site
                if case == "release":
                    clocks[174].append(self.waveform(words(release, label), speed))
                if case == "retarget":
                    clocks[174].append(self.waveform(words(named, alternate), speed))
                    changed[i] = opposite
            elif case in ("shared", "different_reference", "no_reference"):
                if case != "no_reference":
                    direction = 1 - side if case == "different_reference" else side
                    opening = self.waveform(words(lead, source, direction), speed)
                    if 3 + len(opening) / TICK_SAMPLES + HISTORY_TICKS >= CUE_TICK:
                        raise ValueError("The opening must leave the microphone before Mara asks for a grip")
                    clocks[3].append(opening)
                    selection[i] = opposite if case == "different_reference" else site
                clocks[CUE_TICK].append(self.waveform(words(shared, label), speed))
            elif case == "ordinary_talk":
                clocks[CUE_TICK].append(self.waveform(words(talk, label), speed))
        return clocks, selection, changed


@torch.inference_mode()
def run(learner, policy, body, lesson, args, case, device):
    rng = np.random.default_rng(args.seed + 13)
    count = args.worlds
    room = WorkingTrial(count, args.seed, no_tool=case in ("release", "retarget"))
    clocks, requested, changed = lesson.scene(room, rng, case)
    fault = room.fault_site.copy()
    state = body.start(count)
    raw = torch.from_numpy(room.observe()).to(device)
    previous = torch.full((count, 5), -1, dtype=torch.long, device=device)
    view = raw[:, None].expand(-1, HISTORY, -1).clone()
    referent = Referent.start(raw, WIDTH)
    intent = WorkIntent.start(raw)
    ended = np.zeros(count, dtype=bool)
    repaired = ended.copy()
    first_grip = np.full(count, -1, dtype=np.int64)
    first_tick = np.full(count, -1, dtype=np.int64)
    started_work = np.full(count, -1, dtype=np.int64)
    held_before_release = np.zeros(count, dtype=bool)
    released = np.zeros(count, dtype=bool)
    retargeted = np.zeros(count, dtype=bool)
    end_of_request = CUE_TICK + np.array([len(wave) / TICK_SAMPLES for wave in clocks[CUE_TICK]]) \
        if clocks[CUE_TICK] else np.full(count, CUE_TICK)
    end_of_second = 174 + np.array([len(wave) / TICK_SAMPLES for wave in clocks[174]]) \
        if clocks[174] else np.full(count, 174)
    for tick in range(256 if room.no_tool else 214):
        if tick == 174 and case == "release":
            held_before_release = room.connected >= 0
        if clocks.get(tick):
            for mouth, phrase in zip(room.mara_voice, clocks[tick], strict=True):
                mouth.enqueue(phrase)
        samples = torch.from_numpy(np.stack([ear.history for ear in room.microphones])).to(device)
        _, gates = learner.followup_listen(samples)
        store, _ = referent.openings(gates)
        if bool(store.any()):
            appearance, _ = learner.followup_view(view[store], samples[store])
            referent.keep(store, appearance)
        before_work = intent.active.clone()
        sounding, ready = policy.listen(learner, samples)
        finished = (raw[:, HEARING_END] >= 1) | (raw[:, HEARING_END + 2] >= 1)
        intent.hear(policy, sounding, ready, referent.held, referent.available, finished)
        began = (intent.active & ~before_work).cpu().numpy() & (started_work < 0)
        started_work[began] = tick
        focus = intent.focus(policy, learner, view)
        previous, state = body.drive(raw, focus, previous, state)
        sensed, _, audit = room.step(previous.cpu().numpy())
        raw = torch.from_numpy(sensed).to(device)
        view = torch.cat((view[:, 1:], raw[:, None]), dim=1)
        just_gripped = (room.connected >= 0) & ~ended & (first_grip < 0)
        first_grip[just_gripped] = room.connected[just_gripped]
        first_tick[just_gripped] = room.clock
        repaired |= audit["finished"] & ~ended
        ended |= audit["done"]
        if tick >= 174 and case == "release":
            released |= (tick >= end_of_second - 2) & held_before_release & ~intent.active.cpu().numpy() & (room.jaw < 0.42)
        if tick >= 174 and case == "retarget":
            retargeted |= (tick >= end_of_second - 2) & (first_grip == requested) & (room.connected == changed)
    followed = (requested >= 0) & (first_grip == requested)
    score = {"trials": count, "first_grip": int((first_grip >= 0).sum()),
            "gripped_requested_fitting": int(followed.sum()),
            "gripped_physical_repair": int((first_grip == fault).sum()), "repaired": int(repaired.sum()),
            "gripped_before_request": int(((first_tick >= 0) & (first_tick < CUE_TICK)).sum()),
            "started_without_request": int(((started_work >= 0) & (started_work < CUE_TICK)).sum()),
            "started_after_request": int((started_work >= CUE_TICK).sum()),
            "started_before_final_250ms": int(((started_work >= CUE_TICK) & (started_work < end_of_request - 2)).sum()),
            "held_before_release": int(held_before_release.sum()), "released_on_request": int(released.sum())}
    if case == "retarget":
        score["gripped_both_in_order"] = int(retargeted.sum())
    return score, followed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-attention", type=Path, required=True)
    parser.add_argument("--work-body", type=Path, required=True)
    parser.add_argument("--work-held-out", type=Path, required=True)
    parser.add_argument("--earlier-held-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=72)
    parser.add_argument("--seed", type=int, default=9581654)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("Choose a positive number of parallel workshops")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    learner, _ = load_stream(args.checkpoint, device)
    body = load_work_body(args.work_body, device)
    attention = load_work_attention(args.work_attention, device)
    lesson = HeldOutTurns(args)
    report = {}
    followed = {}
    for case in CASES:
        report[case], followed[case] = run(learner, attention, body, lesson, args, case, device)
        print(case, report[case], flush=True)
    report["paired"] = {"trials": args.worlds,
                        "both_named_fittings": int((followed["named"] & followed["different_name"]).sum()),
                        "both_referenced_fittings": int((followed["shared"] & followed["different_reference"]).sum())}
    print("paired", report["paired"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Test whether Mara can use Ember's answer to complete a real repair."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from hearth.inspector.__main__ import export_recording
from hearth.inspector.stream import StreamSession
from .experience_training import _grade
from .split_view import DETAILS, InspectionCaregiver
from .turn_training import MatchedMara


@torch.inference_mode()
def encounter(args: argparse.Namespace, mara: MatchedMara, seed: int, topic: str, mode: str) -> dict:
    settings = argparse.Namespace(**{**vars(args), "access": "ember", "timing": None, "inspection": topic,
                                     "seed": seed, "rehearse_at": None,
                                     "speech_policy": args.speech_policy if mode == "learned" else None})
    session = StreamSession(settings, mara=mara)
    room = session.world
    at = room.fault_site[0]
    traits = np.array([room.sizes[0, at], room.colors[0, at], room.fault[0]], dtype=np.int64)
    requested = DETAILS.index(topic)
    saw_question = False
    question = ""
    reports = []
    heard = ""
    frames = [session.frame()] if args.replays and mode == "learned" else None
    while room.active[0]:
        phrase = session.messages["caregiver"]
        if phrase and phrase["text"].endswith("?"):
            saw_question = True
            question = question or phrase["text"]
        if mode == "answer" and not session.practice_at and saw_question and not room.mara_voice[0].speaking:
            session.practice_at = (room.clock,)
        session.step()
        if frames is not None:
            frames.append(session.frame())
        spoken = session.messages["ember"]
        if spoken and spoken["tick"] == room.clock:
            reports.append((room.clock, spoken["text"]))
        if room.latest[0]:
            heard = room.latest[0]
    answer = reports[-1][1] if reports else ""
    stated = _grade(answer.encode(), traits)
    decoded = _grade(heard.encode(), traits)
    result = {"question": question, "answer": answer, "heard": heard, "utterances": reports,
              "correct": stated[requested], "focused": stated[requested] and sum(stated) == 1,
              "heard_correct": decoded[requested], "repair": bool(session.tallies["repairs"])}
    if frames is not None and result["focused"] and result["repair"]:
        replay = args.replays / f"{seed}-{topic}.html"
        export_recording(session, frames, replay)
        result["replay"] = str(replay)
    return result


def trial(args: argparse.Namespace, case: tuple[int, str]) -> dict:
    seed, topic = case
    mara = MatchedMara(args.key)
    mara.instructions = InspectionCaregiver.instructions
    modes = ("quiet", "answer", "learned") if args.speech_policy else ("quiet", "answer")
    return {"seed": seed, "missing": topic, **{mode: encounter(args, mara, seed, topic, mode) for mode in modes}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--speech-policy", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, help="Save learned exchanges that answer the question and complete the repair")
    parser.add_argument("--seed", type=int, default=955103)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    args = parser.parse_args()
    if min(args.count, args.workers) <= 0:
        parser.error("Choose positive trial and worker counts")
    torch.set_num_threads(1)
    openings = [(args.seed + 17 * i, DETAILS[i % len(DETAILS)]) for i in range(args.count)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        cases = list(pool.map(lambda case: trial(args, case), openings))
    modes = ("quiet", "answer", "learned") if args.speech_policy else ("quiet", "answer")
    scores = {mode: {key: sum(case[mode][key] for case in cases) for key in
                     ("correct", "focused", "heard_correct", "repair")} for mode in modes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"jobs": len(cases), "outcomes": scores, "exchanges": cases}, indent=2) + "\n")
    print(scores, flush=True)


if __name__ == "__main__":
    main()

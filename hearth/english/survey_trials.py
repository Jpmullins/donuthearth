"""Test whether a spoken description lets Mara find the right fitting."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from hearth.inspector.__main__ import export_recording
from hearth.inspector.stream import StreamSession
from .inventory import SIZES
from .survey_training import correct
from .followup_world import FollowUpCaregiver
from .survey_world import SurveyCaregiver
from .turn_training import MatchedMara
from .world import COLORS


class MatchedSurvey(MatchedMara, SurveyCaregiver):
    """Share Mara's choices wherever the paired observations are identical."""


class MatchedFollowUp(MatchedMara, FollowUpCaregiver):
    """Share Mara's responses to identical observations in the delayed lesson."""


@torch.inference_mode()
def visit(args: argparse.Namespace, seed: int, mara: MatchedSurvey, *, speaking: bool, prior_body: bool = False) -> dict:
    config = argparse.Namespace(**{**vars(args), "seed": seed, "survey": True, "survey_held": True,
                                   "timing": None, "rehearse_at": None, "inspection": None, "care": None,
                                   "access": "partner", "speech_policy": args.speech_policy if speaking else None,
                                   "followup_speech": speaking, "releasable_hose": bool(args.work_body),
                                   "work_body": args.work_body if not prior_body else None,
                                   "work_attention": args.work_attention if not prior_body else None})
    session = StreamSession(config, mara=mara)
    room = session.world
    target = int(room.fault_site[0])
    label = 2 * int(room.sizes[0, target]) + int(room.colors[0, target])
    task = session.frame()["observer"]["surveyTask"]
    exchanges = [{"tick": message["tick"], "speaker": actor, "said": message["text"]}
                 for actor, message in session.messages.items() if message]
    heard = ""
    described = arrived = None
    first_grip_tick = first_target_grip_tick = None
    first_grip_site = None
    history = [session.frame()] if args.replays and speaking and not prior_body else None
    for _ in range(args.ticks):
        session.step()
        if history is not None:
            history.append(session.frame())
        if room.latest[0] and room.latest[0] != heard:
            heard = room.latest[0]
            if described is None and correct(heard.encode(), label):
                described = room.clock
            exchanges.append({"tick": room.clock, "heard_by_mara": heard})
        for actor, message in session.messages.items():
            if message and message["tick"] == room.clock:
                exchanges.append({"tick": room.clock, "speaker": actor, "said": message["text"]})
        if arrived is None and room.partner_site[0] == target and room._arrived()[0]:
            arrived = room.clock
        if room.connected[0] >= 0 and room.active[0]:
            if first_grip_tick is None:
                first_grip_tick = room.clock
                first_grip_site = int(room.connected[0])
            if first_target_grip_tick is None and room.connected[0] == target:
                first_target_grip_tick = room.clock
        if session.tallies["repairs"] >= 1 or not room.active[0]:
            break
    result = {"question_goal": task, "target": f"{SIZES[label // 2]} {COLORS[label % 2]}",
              "recognized_tick": described, "arrival_tick": arrived, "repaired": session.tallies["repairs"] > 0,
              "first_grip_tick": first_grip_tick, "first_grip_correct": first_grip_site == target,
              "target_grip_tick": first_target_grip_tick,
              "exchanges": exchanges}
    if args.followup_lesson:
        question = next((turn["tick"] for turn in exchanges if turn.get("speaker") == "caregiver"
                         and turn["tick"] >= 118), None)
        speech = [turn["tick"] for turn in exchanges if turn.get("speaker") == "ember"]
        result.update(question_tick=question, first_reply_tick=speech[0] if speech else None,
                      answered_before_question=bool(speech and question is not None and speech[0] < question))
    if history is not None and described is not None and arrived is not None and described < arrived:
        replay = args.replays / f"survey-{seed}.html"
        export_recording(session, history, replay)
        result["replay"] = str(replay)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--work-body", type=Path)
    parser.add_argument("--work-attention", type=Path)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--speech-policy", type=Path)
    parser.add_argument("--followup-lesson", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2629114)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    args = parser.parse_args()
    if bool(args.speech_policy) == bool(args.followup_lesson):
        parser.error("Choose a speech policy for an ordinary survey or supply a delayed-question lesson")
    if bool(args.work_body) != bool(args.work_attention):
        parser.error("Use both work checkpoints to compare coordination")
    if min(args.count, args.workers, args.ticks) <= 0:
        parser.error("Choose positive trial, worker, and tick counts")
    torch.set_num_threads(1)

    def pair(seed: int) -> dict:
        mara = (MatchedFollowUp if args.followup_lesson else MatchedSurvey)(args.key)
        result = {"seed": seed, "quiet": visit(args, seed, mara, speaking=False),
                  "spoken": visit(args, seed, mara, speaking=True)}
        if args.work_body:
            result["earlier_body"] = visit(args, seed, mara, speaking=True, prior_body=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(pair, (args.seed + 17 * index for index in range(args.count))))
    summary = {}
    for name in ("quiet", "spoken", "earlier_body") if args.work_body else ("quiet", "spoken"):
        choices = [row[name] for row in rows]
        summary[name] = {"recognized": sum(value["recognized_tick"] is not None for value in choices),
                         "found_target": sum(value["arrival_tick"] is not None for value in choices),
                         "repaired": sum(value["repaired"] for value in choices),
                         "first_grip_correct": sum(value["first_grip_correct"] for value in choices),
                         "gripped_target": sum(value["target_grip_tick"] is not None for value in choices)}
        if args.followup_lesson:
            summary[name]["answered_before_question"] = sum(value["answered_before_question"] for value in choices)
            summary[name]["recognized_and_arrived"] = sum(
                value["recognized_tick"] is not None and value["arrival_tick"] is not None
                and value["recognized_tick"] < value["arrival_tick"] for value in choices)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"trials": len(rows), "scores": summary, "exchanges": rows}, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

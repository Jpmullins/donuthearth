"""Test whether Mara and Ember coordinate at the physical supply handle."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from hearth.inspector.__main__ import export_recording
from hearth.inspector.stream import StreamSession
from .care_world import CaregiverAtSupply, WorkshopCaregiver
from .split_view import DETAILS
from .turn_training import MatchedMara


class MatchedCaregiver(MatchedMara, CaregiverAtSupply):
    """Keep the supply action available while sharing identical caregiver turns."""


class MatchedWorkshopCaregiver(MatchedMara, WorkshopCaregiver):
    """Keep both workshop tasks available in a matched comparison."""


@torch.inference_mode()
def encounter(args: argparse.Namespace, seed: int, mara: MatchedMara, *, speech: bool) -> dict:
    configuration = argparse.Namespace(**{**vars(args), "timing": None, "rehearse_at": None, "care": "assisted",
                                          "access": "shared", "seed": seed,
                                          "voice": args.voice if speech else None,
                                          "speech_policy": args.speech_policy if speech else None})
    session = StreamSession(configuration, mara=mara)
    room = session.world
    frames = [session.frame()] if args.replays and speech else None
    messages = []
    contacted = handle = transferred = None
    intake = sensation = 0.0
    initial = float(room.sensation[0])
    for _ in range(args.ticks):
        session.step()
        sensation += float(room.sensation[0])
        intake += float(room.transferred[0])
        if contacted is None and room.pump_contact[0]:
            contacted = room.clock
        if handle is None and room.supply_open()[0]:
            handle = room.clock
        if transferred is None and room.transferred[0] > 0:
            transferred = room.clock
        if frames is not None:
            frames.append(session.frame())
        for speaker, last in session.messages.items():
            if last and last["tick"] == room.clock:
                messages.append({"actor": speaker, "tick": room.clock, "said": last["text"]})
    outcome = {"contact_tick": contacted, "handle_tick": handle, "transfer_tick": transferred,
               "intake": round(intake, 2), "initial_sensation": initial, "final_sensation": float(room.sensation[0]),
               "mean_sensation": float(sensation / args.ticks), "repairs": session.tallies["repairs"], "spoken": messages}
    if frames is not None and transferred is not None and any(x["actor"] == "ember" for x in messages):
        path = args.replays / f"assisted-{seed}.html"
        export_recording(session, frames, path)
        outcome["replay"] = str(path)
    return outcome


def compare(args: argparse.Namespace, seed: int) -> dict:
    caregiver = MatchedWorkshopCaregiver if args.inspection else MatchedCaregiver
    mara = caregiver(args.key)
    return {"seed": seed, "quiet": encounter(args, seed, mara, speech=False),
            "spoken": encounter(args, seed, mara, speech=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--speech-policy", type=Path, required=True)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--inspection", choices=(*DETAILS, "mixed"), help="Include Mara's limited inspection window")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--ticks", type=int, default=180)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=617249)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    args = parser.parse_args()
    if min(args.count, args.workers, args.ticks) <= 0:
        parser.error("Choose positive trial, worker, and tick counts")
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        exchanges = list(pool.map(lambda seed: compare(args, seed), (args.seed + 13 * i for i in range(args.count))))
    scores = {mode: {"contacted": sum(row[mode]["contact_tick"] is not None for row in exchanges),
                     "replenished": sum(row[mode]["transfer_tick"] is not None for row in exchanges),
                     "mean_sensation": sum(row[mode]["mean_sensation"] for row in exchanges) / len(exchanges),
                     "repairs": sum(row[mode]["repairs"] for row in exchanges)} for mode in ("quiet", "spoken")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"lives": len(exchanges), "scores": scores, "exchanges": exchanges}, indent=2) + "\n")
    print(scores, flush=True)


if __name__ == "__main__":
    main()

"""Compare continuing workshops with and without Ember's learned help-seeking drive."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from hearth.inspector.__main__ import export_recording
from hearth.inspector.stream import StreamSession
from .care_trials import MatchedWorkshopCaregiver


@torch.inference_mode()
def visit(args: argparse.Namespace, seed: int, mara: MatchedWorkshopCaregiver, *, asks: bool) -> dict:
    configuration = argparse.Namespace(**{**vars(args), "seed": seed, "timing": None, "rehearse_at": None,
                                          "inspection": "mixed", "care": "assisted", "access": "ember",
                                          "screened_port": True, "request_policy": args.request_policy if asks else None})
    session = StreamSession(configuration, mara=mara)
    room = session.world
    record = [session.frame()] if asks and args.replays else None
    contact = flow = None
    intake = discomfort = 0.0
    request_count = 0
    exchanges = []
    heard = ""
    for _ in range(args.ticks):
        sensation = float(room.sensation[0])
        hidden = not room.port_visible()[0]
        session.step()
        if contact is None and room.pump_contact[0]:
            contact = room.clock
        if flow is None and room.transferred[0] > 0:
            flow = room.clock
        intake += float(room.transferred[0])
        discomfort += float(room.sensation[0])
        if record is not None:
            record.append(session.frame())
        if room.latest[0] and room.latest[0] != heard:
            heard = room.latest[0]
            exchanges.append({"tick": room.clock, "heard_by_mara": heard})
        for participant, entry in session.messages.items():
            if entry and entry["tick"] == room.clock:
                note = {"tick": room.clock, "participant": participant, "said": entry["text"]}
                if participant == "ember":
                    kind = session.last_voice_drive
                    note.update(drive=kind, after_contact=contact is not None and contact < room.clock,
                                port_hidden=bool(hidden), prior_sensation=sensation)
                    request_count += kind == "request"
                exchanges.append(note)
    result = {"contact_tick": contact, "flow_tick": flow, "intake": round(intake, 2),
              "mean_sensation": discomfort / args.ticks, "repairs": session.tallies["repairs"],
              "requests": request_count, "exchanges": exchanges}
    if record is not None and flow is not None and request_count:
        replay = args.replays / f"request-{seed}.html"
        export_recording(session, record, replay)
        result["replay"] = str(replay)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--request-policy", type=Path, required=True)
    parser.add_argument("--speech-policy", type=Path, help="Allow the previously learned reply policy in both branches")
    parser.add_argument("--near-port", action="store_true", help="Use openings within a step of the port")
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--ticks", type=int, default=175)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1257119)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    args = parser.parse_args()
    if min(args.count, args.workers, args.ticks) <= 0:
        parser.error("Choose positive trial counts")
    torch.set_num_threads(1)

    def compare(seed: int) -> dict:
        mara = MatchedWorkshopCaregiver(args.key)
        return {"seed": seed, "control": visit(args, seed, mara, asks=False),
                "trying_requests": visit(args, seed, mara, asks=True)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        paired = list(pool.map(compare, (args.seed + 19 * i for i in range(args.count))))
    totals = {}
    for mode in ("control", "trying_requests"):
        rows = [pair[mode] for pair in paired]
        totals[mode] = {"contacted": sum(row["contact_tick"] is not None for row in rows),
                        "replenished": sum(row["flow_tick"] is not None for row in rows),
                        "requested": sum(row["requests"] > 0 for row in rows),
                        "mean_discomfort": sum(row["mean_sensation"] for row in rows) / len(rows),
                        "repairs": sum(row["repairs"] for row in rows)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"workshops": len(paired), "totals": totals, "pairs": paired}, indent=2) + "\n")
    print(totals, flush=True)


if __name__ == "__main__":
    main()

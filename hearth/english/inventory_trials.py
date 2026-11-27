"""Run the four-fitting bench with sound in both directions."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import torch

from hearth.inspector.session import ReferenceSession
from .air import CaregiverEar, SoundLink
from .ear import CaregiverVoice
from .inventory import AudibleInventoryBench
from .inventory_audio import load_audible_inventory
from .inventory_caregiver import LunaInventoryCaregiver
from .inventory_training import INVENTORY_CASES
from .reporting import validate
from .voice import load_voice


def pilot(args: argparse.Namespace, ear: CaregiverEar, teacher_voice: CaregiverVoice) -> list[dict]:
    luna = LunaInventoryCaregiver(key_file=args.luna_key)
    results = []
    for seed in args.pilot_seed:
        for access in ("partner", "ember"):
            session = ReferenceSession(args.inventory, seed, access, inventory=True, voice_path=args.voice,
                                       ear=ear, caregiver_voice=teacher_voice, llm_caregiver=luna)
            opening = session.frame()
            while not any(session.tallies.values()):
                session.step()
            result = {"seed": seed, "access": access, "opening": opening["canisters"],
                      "opening_message": opening["messages"]["caregiver"], "ticks": session.world.clock,
                      "result": session.tallies, "last_turns": session.world.memory[0], "events": session.events}
            results.append(result)
            print(seed, access, session.tallies, flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("runs/english-inventory-audio/ember.pt"))
    parser.add_argument("--voice", type=Path, default=Path("runs/english-inventory-voice/voice.pt"))
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--luna-key", type=Path)
    parser.add_argument("--pilot-seed", type=int, action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("runs/english-inventory-audio/wave-metrics.json"))
    parser.add_argument("--worlds", type=int, default=128)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("Provide a positive validation count")
    torch.set_num_threads(2)
    ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
    voice = CaregiverVoice(str(args.runtime / "espeak-ng"))
    if args.pilot_seed:
        report = {"luna_pilots": pilot(args, ear, voice)}
    else:
        device = torch.device("cpu")
        actor, _ = load_audible_inventory(args.inventory, device)
        organ = load_voice(args.voice, device)
        rendered: dict[bytes, bytes] = {}

        def transmission(world: AudibleInventoryBench):
            if world.muted:
                return lambda utterances: None
            return SoundLink(organ, ear.hear, world, rendered).send

        results = validate(actor, args.worlds, 241728, question_rate=0.84, extra_cases=INVENTORY_CASES,
                           bench=partial(AudibleInventoryBench, caregiver=voice), transmitter=transmission)
        report = {"waveforms_both_ways": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

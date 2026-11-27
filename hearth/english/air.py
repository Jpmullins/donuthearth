"""Carry Ember's generated waveforms to the caregiver's independent ear."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import lru_cache, partial
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from .converse import evaluate, load_conversation
from .ear import AuditoryWorld, CaregiverVoice, load_auditory
from .listen import ListeningWorld
from .voice import Voice, load_voice, pcm


class CaregiverEar:
    def __init__(self, program: Path, acoustic_model: Path) -> None:
        self.program, self.acoustic_model = program.resolve(), acoustic_model.resolve()
        if not self.program.is_file() or not self.acoustic_model.is_file():
            raise ValueError("The caregiver ear requires a whisper-cli executable and its model file")

    @lru_cache(maxsize=128)
    def hear(self, audio: bytes) -> bytes:
        # The recognizer is external to Ember and accepts only a pressure-wave recording.
        with TemporaryDirectory() as folder:
            sound = Path(folder) / "incoming.wav"
            sound.write_bytes(audio)
            result = subprocess.run([str(self.program), "-m", str(self.acoustic_model), "-t", "4",
                                     "-nt", "-np", "-f", str(sound)], check=True, capture_output=True)
        return b" ".join(result.stdout.split())


class SoundLink:
    def __init__(self, organ: Voice, hear: Callable[[bytes], bytes], world: ListeningWorld,
                 rendered: dict[bytes, bytes] | None = None) -> None:
        self.organ, self.hear, self.world = organ, hear, world
        self.rendered = rendered
        self.last_emitted: dict[int, bytes] = {}

    def send(self, expressions: list[bytes]) -> None:
        rows = [i for i, line in enumerate(expressions) if line]
        if not rows:
            self.last_emitted = {}
            return
        unique = list(dict.fromkeys(expressions[i] for i in rows))
        shared = self.rendered if self.rendered is not None else {}
        if len(shared) > 256:
            shared.clear()
        missing = [line for line in unique if line not in shared]
        if missing:
            # A frozen voice renders the same physical wave for the same emitted sequence.
            shared.update({line: pcm(wave) for line, wave in zip(missing, self.organ.express(missing), strict=True)})
        self.last_emitted = {i: shared[expressions[i]] for i in rows}
        interpreted = [b""] * self.world.count
        if not self.world.muted:
            audience = self.world.can_hear_ember()
            for i, wave in self.last_emitted.items():
                if audience[i]:
                    interpreted[i] = self.hear(wave)
        self.world.receive_from_ember(interpreted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversation", type=Path, default=Path("runs/english-conversation/ember.pt"))
    parser.add_argument("--voice", type=Path, default=Path("runs/english-voice/voice.pt"))
    parser.add_argument("--recognizer", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--teacher-voice", help="Enable audible input for an auditory conversation checkpoint")
    parser.add_argument("--out", type=Path, default=Path("runs/english-voice/air-validation.json"))
    parser.add_argument("--worlds", type=int, default=96)
    parser.add_argument("--seed", type=int, default=422167)
    args = parser.parse_args()
    if args.worlds <= 0:
        parser.error("Use a positive workshop count")
    torch.set_num_threads(2)
    device = torch.device("cpu")
    ear = CaregiverEar(args.recognizer, args.recognizer_model)
    workshop = ListeningWorld
    if args.teacher_voice:
        actor, checkpoint = load_auditory(args.conversation, device)
        workshop = partial(AuditoryWorld, caregiver=CaregiverVoice(args.teacher_voice))
    else:
        actor, checkpoint = load_conversation(args.conversation, device)
    audio_motor = load_voice(args.voice, device)
    def transmitter(world: ListeningWorld) -> Callable[[list[bytes]], None]:
        if world.muted:
            return lambda expressions: None
        return SoundLink(audio_motor, ear.hear, world).send

    ordinary = evaluate(actor, args.worlds, args.seed, jobs=1, manual_supply=checkpoint.get("manual_supply", False),
                        transmitter=transmitter, workshop=workshop)
    ordinary["ember_audio_blocked"] = ordinary.pop("ember_text_blocked")
    ordinary["ember_audio_referent_swapped"] = ordinary.pop("ember_referent_swapped")
    if args.teacher_voice:
        ordinary["caregiver_audio_blocked"] = ordinary.pop("caregiver_text_blocked")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed": args.seed, "workshops": args.worlds,
                                    "matched_opening_jobs": ordinary}, indent=2) + "\n", encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()

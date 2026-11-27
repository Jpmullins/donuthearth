"""Score an independent listener's interpretation of Ember's emitted waveform."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from .air import CaregiverEar
from .care_training import assess
from .question_training import evaluate
from .stream_experience import GroupedExperience, load_stream
from .voice import load_voice, pcm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--rack", type=Path, required=True)
    parser.add_argument("--care", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--voice-variant", default="en-us")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=81362)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    actor, _ = load_stream(args.checkpoint, device)
    voice = load_voice(args.voice, device)
    listener = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
    args.recent_event = isinstance(actor, GroupedExperience)
    args.held_out = args.rack
    recognized = {b"": b""}

    with ThreadPoolExecutor(max_workers=4) as workers:
        def listen_back(lines: list[bytes]) -> list[bytes]:
            new = list(dict.fromkeys(line for line in lines if line not in recognized))
            if new:
                waveform = voice.express(new)
                recognized.update(zip(new, workers.map(listener.hear, map(pcm, waveform)), strict=True))
            return [recognized[line] for line in lines]

        scores = {}
        for name, play in (("written", None), ("heard", listen_back)):
            scores[name] = {"rack": evaluate(actor, args, device, listen_back=play),
                            "care": assess(actor, args.care, args.teacher_voice, device, args.seed,
                                           voice_variant=args.voice_variant, listen_back=play)}
            print(name, scores[name]["rack"]["scores"], scores[name]["care"]["scores"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"caregiver_voice": args.voice_variant, **scores}, indent=2) + "\n")


if __name__ == "__main__":
    main()

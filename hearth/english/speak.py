"""Learn audible expression from the caregiver's synchronized sound and text."""

from __future__ import annotations

import argparse
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import wave
from collections.abc import Callable

import torch
from torch.nn import functional as F

from .converse import Conversation, TextMotor, load_conversation
from .interaction import Body
from .listen import ListeningWorld
from .model import encode
from .voice import Voice, analyze, load_voice, pcm


class TalkingBody(Body):
    def __init__(self, model: Conversation, world: ListeningWorld, device: torch.device) -> None:
        super().__init__(model, world, device)
        self.text_motor = TextMotor(model.writer, world, device)

    def advance(self) -> tuple:
        return self.text_motor.advance(self.motor)


def hear_caregiver(synthesizer: str, content: bytes, speed: int = 159, *, voice: str = "en-us") -> bytes:
    # This voice belongs to the caregiver. Ember's motor never calls it.
    sound = subprocess.run([synthesizer, "--stdin", "--stdout", "-v", voice, "-s", str(speed)],
                           input=content, check=True, stdout=subprocess.PIPE).stdout
    # Streaming encoders leave a placeholder length in their WAV headers.
    fixed = BytesIO()
    with wave.open(BytesIO(sound), "rb") as raw, wave.open(fixed, "wb") as out:
        out.setnchannels(raw.getnchannels())
        out.setsampwidth(raw.getsampwidth())
        out.setframerate(raw.getframerate())
        out.writeframes(raw.readframes(raw.getframerate() * 8))
    return fixed.getvalue()


def observe(model: Conversation, synthesizer: str, device: torch.device, seed: int, samples: int,
            workshop: Callable[..., ListeningWorld] | None = None) -> tuple:
    world = (workshop(96, seed, access="mixed") if workshop else
             ListeningWorld(96, seed, access="mixed", hold=False))
    body = TalkingBody(model, world, device)
    forms = {}
    encounters = []
    while len(encounters) < samples:
        body.step()
        for heard in world.delivered:
            if heard is None:
                continue
            content = heard.content
            if content not in forms:
                forms[content] = analyze(hear_caregiver(synthesizer, content))
            encounters.append(content)
    return forms, encounters[:samples]


def listen_back(model: Conversation, voice: Voice, device: torch.device, seed: int, out: Path,
                workshop: Callable[..., ListeningWorld] | None = None) -> list[dict]:
    examples = []
    world = (workshop(24, seed, access="ember") if workshop else
             ListeningWorld(24, seed, access="ember", hold=False))
    body = TalkingBody(model, world, device)
    with torch.inference_mode():
        utterances = []
        for _ in range(18):
            body.step()
            utterances.extend(line for line in body.text_motor.emitted if line)
        selected = list(dict.fromkeys(utterances))
        if not selected:
            return examples
        for i, (text, audio) in enumerate(zip(selected, voice.express(selected), strict=True)):
            name = f"ember-{i + 1:02}.wav"
            (out / name).write_bytes(pcm(audio))
            examples.append({"sound": name, "inferred_text": text.decode("utf-8", errors="replace")})
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--conversation", type=Path)
    family.add_argument("--indexical", type=Path)
    family.add_argument("--inventory", type=Path)
    parser.add_argument("--forms", action="append", type=Path, default=[], help="Observed Luna forms for the four-fitting rack")
    parser.add_argument("--rehearse", type=Path, help="Also hear the caregiver in an earlier English workshop")
    parser.add_argument("--resume-voice", type=Path, help="Continue training an existing learned audio motor")
    parser.add_argument("--teacher-voice", default=shutil.which("espeak-ng"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-voice"))
    parser.add_argument("--encounters", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=64190)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if not args.teacher_voice or min(args.encounters, args.steps, args.learning_rate) <= 0:
        parser.error("Supply eSpeak NG for the caregiver and positive training counts")

    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    workshop = None
    if args.inventory:
        from .inventory import InventoryBench
        from .inventory_training import load_inventory, sample_phrases
        model, _ = load_inventory(args.inventory, device)
        workshop = partial(InventoryBench, forms=sample_phrases(args.forms), question_rate=0.84)
    elif args.indexical:
        from .reporting import ReportingBench, load_reporting
        model, _ = load_reporting(args.indexical, device)
        workshop = ReportingBench
    else:
        model, _ = load_conversation(args.conversation or Path("runs/english-conversation/ember.pt"), device)
    voice = load_voice(args.resume_voice, device).train() if args.resume_voice else Voice().to(device)
    forms, encounters = observe(model, args.teacher_voice, device, args.seed, args.encounters, workshop)
    if args.rehearse:
        previous, _ = load_conversation(args.rehearse, device)
        older_forms, older_encounters = observe(previous, args.teacher_voice, device, args.seed + 1, 2000)
        forms.update(older_forms)
        encounters.extend(older_encounters)
    keys = {content: index for index, content in enumerate(forms)}
    letters = encode(list(keys), device)
    heard = torch.stack([spectrum for spectrum, _ in forms.values()]).to(device)
    spoken = torch.tensor([duration for _, duration in forms.values()], dtype=torch.float32, device=device)
    times = (spoken / 200).log()
    history = []
    optimizer = torch.optim.AdamW(voice.parameters(), lr=args.learning_rate)
    observed = torch.tensor([keys[line] for line in encounters], device=device)
    print(f"Heard {len(encounters)} utterances with {len(forms)} distinct word sequences", flush=True)
    for step in range(args.steps):
        if args.resume_voice:
            repeated = observed[torch.randint(len(observed), (12,), device=device)]
            less_often = torch.randint(len(forms), (12,), device=device)
            indices = torch.cat((repeated, less_often))
        else:
            indices = observed[torch.randint(len(observed), (24,), device=device)]
        movements, duration = voice(letters[indices])
        sound = heard[indices]
        volume = 0.35 + 0.65 * sound.clamp(0, 3)
        if args.resume_voice:
            local_strength = sound.square().mean(-1, keepdim=True).sqrt()
            volume = volume / (0.45 + local_strength)
        loss = ((movements - sound).abs() * volume).mean()
        loss = loss + 0.4 * F.l1_loss(movements.diff(dim=1), sound.diff(dim=1))
        loss = loss + 0.7 * F.mse_loss(duration, times[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(voice.parameters(), 2.0)
        optimizer.step()
        if (step + 1) % 150 == 0 or step == 0 or step + 1 == args.steps:
            history.append({"steps": step + 1, "acoustic_error": float(loss.detach())})
            print(f"{step + 1:>5} acoustic updates  error {loss.item():.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-acoustic-v1", "weights": voice.state_dict(), "updates": args.steps},
               args.out / "voice.pt")
    examples = listen_back(model, voice.eval(), device, args.seed + 1, args.out, workshop)
    report = {"seed": args.seed, "encounters": len(encounters), "utterance_types_heard": len(forms),
              "training": history, "recordings_from_fresh_workshops": examples}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print((args.out / "metrics.json").resolve())


if __name__ == "__main__":
    main()

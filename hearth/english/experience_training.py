"""Acquire language from Mara's sensed inspection events, starting from random weights."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_END
from .experience import Experience
from .model import PAD, encode
from .speak import hear_caregiver
from .voice import Voice, analyze, load_voice


def sensory(path: Path, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    with np.load(path) as data:
        return (torch.as_tensor(data["physical"], device=device),
                torch.as_tensor(data["sound"], device=device), encode(data["said"].tolist(), device))


def grounding(forecast: Tensor, target: Tensor) -> Tensor:
    forecast = F.normalize(forecast, dim=-1)
    target = F.normalize(target, dim=-1)
    similarity = forecast @ target.T
    return (1 - similarity.diagonal()).mean() + 0.18 * F.cross_entropy(
        8 * similarity, torch.arange(len(target), device=target.device))


def train(args: argparse.Namespace, device: torch.device) -> Experience:
    frames, heard, speech = sensory(args.encounters, device)
    writing_frames, writing_targets = frames, speech
    if args.visible_encounters:
        visible_frames, _, visible_speech = sensory(args.visible_encounters, device)
        writing_frames = torch.cat((frames, visible_frames))
        writing_targets = torch.cat((speech, visible_speech))
    actor = Experience().to(device)
    slow_vision = deepcopy(actor.vision).requires_grad_(False)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.00042)
    for step in range(args.steps):
        pick = torch.randint(len(frames), (args.batch,), device=device)
        episode = frames[pick]
        recent = episode[:, :1]
        latest = episode[:, -1, :LIGHT_END]
        acoustic = heard[pick]
        writing = torch.randint(len(writing_frames), (args.batch,), device=device) if args.visible_encounters else pick
        words = writing_targets[writing]
        width = int((words != PAD).sum(1).max())
        words = words[:, :width]
        listen, _ = actor.remember(recent, (acoustic + torch.randn_like(acoustic) * 0.025).clamp_min(0))
        image, forecast = actor.anticipate(listen, recent)
        change = (latest - recent[:, 0, :LIGHT_END]).abs()
        depicted = ((image - latest).square() * (1 + 10 * change)).mean()
        with torch.no_grad():
            target = slow_vision(episode[:, -3:, :LIGHT_END]).mean(1) - slow_vision(recent[:, 0, :LIGHT_END])
        observed = writing_frames[writing]
        seen = observed + torch.randn_like(observed) * 0.010
        memory, hidden = actor.remember(seen, torch.zeros_like(acoustic))
        expression = actor.write_logits(memory, hidden, words[:, :-1])
        speak = F.cross_entropy(expression.flatten(0, 1), words[:, 1:].flatten(), ignore_index=PAD)
        loss = speak + 4 * depicted + 0.15 * grounding(forecast, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for target_params, source in zip(slow_vision.parameters(), actor.vision.parameters(), strict=True):
                target_params.lerp_(source, 0.012)
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(f"{step + 1:5} updates  writing {speak.item():.3f}  vision {depicted.item():.4f}", flush=True)
    return actor.eval()


def train_voice(path: Path, steps: int, synthesizer: str, device: torch.device, speed: int = 159,
                resume: Path | None = None) -> Voice:
    with np.load(path) as data:
        observed = data["said"].tolist()
    phrases = list(dict.fromkeys(observed))
    index = {speech: i for i, speech in enumerate(phrases)}
    visits = torch.tensor([index[speech] for speech in observed], device=device)
    sound, duration = zip(*(analyze(hear_caregiver(synthesizer, phrase, speed)) for phrase in phrases), strict=True)
    sound = torch.stack(sound).to(device)
    band_weight = (sound.mean(dim=(0, 1)) + 0.10).rsqrt()
    band_weight = (band_weight / band_weight.mean()).clamp(0.45, 2.5)
    duration = (torch.tensor(duration, device=device) / 200).log()
    letters = encode(phrases, device)
    voice = load_voice(resume, device).train() if resume else Voice().to(device)
    optimizer = torch.optim.AdamW(voice.parameters(), lr=0.00040 if resume else 0.00085)
    for step in range(steps):
        varied = torch.randint(len(letters), (10,), device=device)
        frequent = visits[torch.randint(len(visits), (10,), device=device)]
        pick = torch.cat((varied, frequent))
        drive, length = voice(letters[pick])
        target = sound[pick]
        loss = ((drive - target).abs() * band_weight * (0.45 + target.clamp(0, 2))).mean()
        transitions = ((drive.diff(dim=1) - target.diff(dim=1)).abs() * band_weight).mean()
        loss += 0.65 * transitions + 0.7 * F.mse_loss(length, duration[pick])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(voice.parameters(), 2.0)
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == steps:
            print(f"{step + 1:5} voice updates  acoustic error {loss.item():.3f}", flush=True)
    return voice.eval()


def _grade(writing: bytes, traits: np.ndarray) -> list[bool]:
    """Observer scoring only. The learner never receives these terms or labels."""
    words = set(re.findall(rb"[a-z]+", writing.lower()))
    options = (({b"small", b"little"}, {b"large", b"big"}), ({b"red"}, {b"blue"}),
               ({b"leak", b"leaking", b"liquid", b"pooling", b"wet", b"water", b"dripping"},
                {b"rattle", b"rattles", b"rattling", b"jam", b"jammed", b"shaking", b"vibrating"}))
    return [bool(words & group[value]) and not bool(words & group[1 - value])
            for group, value in zip(options, traits, strict=True)]


@torch.inference_mode()
def evaluate(actor: Experience, path: Path, device: torch.device) -> dict:
    frames, heard, _ = sensory(path, device)
    with np.load(path) as data:
        traits, examples, exposed = data["traits"], data["said"], data["exposed"]
    truth = frames[:, -1, :LIGHT_END]
    recent = frames[:, :1]
    initial = recent[:, 0, :LIGHT_END]
    change = (truth - initial).abs()
    weight = 1 + 10 * change
    errors = {"unchanged_view": float(((initial - truth).square() * weight).mean())}
    # Select a different spoken expression from an episode with a different fitting or fault.
    alternative = [next(j for j in range(len(traits)) if not np.array_equal(t, traits[j])) for t in traits]
    for label, sound in (("ordinary", heard), ("muted", torch.zeros_like(heard)), ("swapped", heard[alternative])):
        memory, _ = actor.remember(recent, sound)
        image, _ = actor.anticipate(memory, recent)
        errors[label] = float(((image.clamp(0, 1) - truth).square() * weight).mean())

    def reports(views: Tensor, sound: Tensor) -> list[bytes]:
        return actor.write(*actor.remember(views, sound))

    def score(said: list[bytes]) -> dict:
        correct = np.array([_grade(line, reference) for line, reference in zip(said, traits, strict=True)])
        return {"size": int(correct[:, 0].sum()), "color": int(correct[:, 1].sum()),
                "condition": int(correct[:, 2].sum()), "all_three": int(correct.all(1).sum())}

    ordinary = reports(frames, torch.zeros_like(heard))
    written = {"inspection_seen": score(ordinary), "before_inspection": score(reports(recent, torch.zeros_like(heard))),
               "caregiver": score(examples.tolist())}
    return {"jobs": len(traits), "fault_exposed": int(exposed.sum()), "weighted_camera_error": errors,
            "written": written,
            "examples": [{"caregiver": original.decode("utf-8", errors="replace"),
                          "ember": learned.decode("utf-8", errors="replace")}
                         for original, learned in zip(examples[:16], ordinary[:16], strict=True)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounters", type=Path, required=True)
    parser.add_argument("--visible-encounters", type=Path, help="Additional writing encounters where the fault starts visible")
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=48170)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch", type=int, default=28)
    parser.add_argument("--voice-steps", type=int, default=1300)
    parser.add_argument("--voice-only", action="store_true")
    parser.add_argument("--resume-voice", type=Path, help="Continue a learned voice with more speech examples")
    parser.add_argument("--voice-speed", type=int, default=159, help="Speaking rate of the caregiver examples")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch) <= 0 or args.voice_steps < 0:
        parser.error("Choose positive training counts")
    if args.voice_only and not args.voice_steps:
        parser.error("Voice-only training needs a positive update count")
    if not args.voice_only:
        if not args.held_out:
            parser.error("Supply --held-out for the multimodal learner")
        with np.load(args.held_out) as fresh:
            test = set(fresh["seed"])
        for path in (args.encounters, args.visible_encounters):
            if path:
                with np.load(path) as seen:
                    origins = seen["source_seed"] if "source_seed" in seen else seen["seed"]
                    if set(origins) & test or set(seen["seed"]) & test:
                        parser.error("Training and test episodes must come from different openings")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.voice_only:
        before = evaluate(Experience().to(device).eval(), args.held_out, device)
        model = train(args, device)
        torch.save({"format": "hearth-experience-v2", "weights": model.state_dict(), "steps": args.steps,
                    "seed": args.seed}, args.out / "ember.pt")
        after = evaluate(model, args.held_out, device)
        (args.out / "metrics.json").write_text(json.dumps({"initial": before, "learned": after}, indent=2) + "\n")
        print(json.dumps({key: value for key, value in after.items() if key != "examples"}), flush=True)
    if args.voice_steps:
        voice = train_voice(args.encounters, args.voice_steps, args.teacher_voice, device, args.voice_speed,
                            args.resume_voice)
        torch.save({"format": "hearth-acoustic-v1", "weights": voice.state_dict(), "updates": args.voice_steps,
                    "seed": args.seed, "caregiver_speed": args.voice_speed},
                   args.out / "voice.pt")


if __name__ == "__main__":
    main()

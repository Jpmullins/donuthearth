"""Run the workshop with a learning body and an untrained voice."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import wave

import numpy as np
import torch

from .evaluation import counts, evaluate
from .model import Ember, muscle_drives
from .train import Training
from .world import Conditions, Workshop


def save(path: Path, trainer: Training) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(trainer.snapshot(), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "ember-embodied-v3":
        raise ValueError("Expected an embodied Ember checkpoint")
    return checkpoint


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def freeze(path: Path, device: torch.device) -> tuple[Ember, dict]:
    checkpoint = read(path)
    agent = Ember().to(device)
    agent.load_state_dict(checkpoint["weights"])
    return agent.eval(), checkpoint


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if args.resume:
        learner = Training.restore(read(args.resume), device)
    else:
        learner = Training(args.worlds, args.seed, args.language, device)
    if args.adapt:
        if not args.resume:
            raise ValueError("Adaptation starts from an existing checkpoint")
        learner.world.configure(Conditions(spacing=0.87, timeout=60, held_pair=True, friction=0.67, jaw_gain=0.74,
                                           voice_shift=1))
        learner.phase = "changed body"
        learner.schedule = "adapt"
    if args.partial_practice or args.new_experiences:
        if not args.resume:
            raise ValueError("This experiment starts from an existing checkpoint")
        if args.partial_practice:
            learner.world.configure(Conditions(spacing=0.83, timeout=56, held_pair=True, partial_access=True))
            learner.phase = "partial access"
            learner.schedule = "partial"
        else:
            learner.world.configure(Conditions(spacing=0.87, timeout=60, partial_access=True))
            learner.phase = "new situations"
            learner.schedule = "novel"
    origin = learner.frames
    start = perf_counter()
    checkpoint = args.out / "ember.pt"
    history: list[dict] = []
    if learner.frames == 0:
        learner.set_challenge(args.skip_warmup)
        initial = evaluate(learner.agent, learner.world.language, device, seed=19840, worlds=40, jobs=2, full=False)
        history.append({"frames": 0, "phase": "initial weights", **initial["conditions"]["usual"]})
    while learner.frames < origin + args.ticks:
        learner.set_challenge(args.skip_warmup)
        learner.agent.train()
        length = min(args.unroll, (origin + args.ticks - learner.frames + learner.world.count - 1) // learner.world.count)
        experience, log = learner.gather(length)
        error = learner.train_batch(experience)
        if learner.updates % args.report_every == 0:
            report = evaluate(
                learner.agent, learner.world.language, device, seed=19840, worlds=48, jobs=2, full=False,
                development_conditions=learner.world.conditions if learner.schedule == "adapt" else None,
            )
            current = report["conditions"]["usual"]
            entry = {"frames": learner.frames, "phase": learner.phase, "event_loss": error,
                     "on_policy": counts(log), **current}
            history.append(entry)
            print(f"{learner.frames:>10,} {learner.phase:22} "
                  f"{current['finished']:>2}/{current['jobs']} finished  "
                  f"reports {current['first_reports_correct']}/{current['ember_informs_jobs']}  "
                  f"listening {current['first_listener_grips_correct']}/{current['ember_listens_jobs']}  "
                  f"sampled {entry['on_policy']['finished']}/{entry['on_policy']['jobs']}", flush=True)
            save(checkpoint, learner)
            write(args.out / "progress.json", {"progress": history})
    save(checkpoint, learner)
    report = evaluate(learner.agent, learner.world.language, device, seed=78032)
    details = {
        "frames": learner.frames, "new_frames": learner.frames - origin, "workshops": learner.world.count,
        "language_seed": learner.world.language, "seconds": round(perf_counter() - start, 2),
        "parameters": sum(weight.numel() for weight in learner.agent.parameters()),
        "development_progress": history, "evaluation": report,
    }
    write(args.out / "metrics.json", details)
    print_summary(report)
    print(checkpoint.resolve())


def print_summary(report: dict) -> None:
    for title, item in report["conditions"].items():
        print(f"{title:34} {item['finished']:>3}/{item['jobs']} jobs  "
              f"report {item['first_reports_correct']:>3}/{item['ember_informs_jobs']}  "
              f"listen {item['first_listener_grips_correct']:>3}/{item['ember_listens_jobs']}")


def assess(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, checkpoint = freeze(args.checkpoint, device)
    report = evaluate(model, checkpoint["workshop"]["language"], device, seed=args.seed, worlds=args.worlds, jobs=args.jobs)
    if args.out:
        write(args.out, report)
    print_summary(report)


@torch.inference_mode()
def demo(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, checkpoint = freeze(args.checkpoint, device)
    world = Workshop(1, args.seed, checkpoint["workshop"]["language"])
    world.configure(Conditions(access=args.access, spacing=0.87, held_pair=True, timeout=60), opening=True)
    history = model.start(1)
    previous = torch.full((1, 5), -1, device=device, dtype=torch.long)
    senses = world.observe()
    jobs = 0
    audio = nullcontext() if args.wav is None else wave.open(str(args.wav), "wb")
    with audio as recording:
        if recording is not None:
            recording.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
            elapsed = np.arange(1760) / 16_000
            tones = np.sin(2 * np.pi * elapsed[:, None] * np.array([260, 330, 420, 530]))
            tones *= (np.sin(np.pi * elapsed / 0.11) ** 2)[:, None]
            click = np.sin(2 * np.pi * elapsed * 880) * np.exp(-elapsed * 65)
        while jobs < args.jobs:
            scores, _, _, history = model(torch.as_tensor(senses, device=device)[None], previous[None], history)
            previous = muscle_drives(scores[0].argmax(-1))
            senses, _, audit = world.step(previous.cpu().numpy())
            if world.done[0]:
                jobs += 1
            inc = "" if not world.other_voice[0].any() else str(int(world.other_voice[0].argmax()) + 1)
            out = "" if not world.own_voice[0].any() else str(int(world.own_voice[0].argmax()) + 1)
            result = " repaired" if audit["finished"][0] else " timed out" if audit["done"][0] else ""
            print(f"{world.clock:>4}  feet {world.feet[0, 0]:+.2f} {world.feet[0, 1]:+.2f}  "
                  f"jaw {world.jaw[0]:.2f}  bearing load {world.load[0]:.2f}  "
                  f"partner tone {inc or '-'}  Ember tone {out or '-'}{result}")
            if recording is not None:
                # Render the observed frequency bands for an observer's stereo recording.
                channels = np.column_stack((tones @ world.other_voice[0], tones @ world.own_voice[0]))
                if audit["finished"][0]:
                    channels += click[:, None] * 0.55
                recording.writeframes((channels * 12_000).astype("<i2").tobytes())


def positive(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def main() -> None:
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train")
    training.add_argument("--ticks", type=positive, default=8_000_000)
    training.add_argument("--worlds", type=positive, default=384)
    training.add_argument("--unroll", type=positive, default=48)
    training.add_argument("--seed", type=int, default=47)
    training.add_argument("--language", type=int, default=127)
    training.add_argument("--out", type=Path, default=Path("runs/embodied"))
    training.add_argument("--resume", type=Path)
    training.add_argument("--report-every", type=positive, default=25)
    continuation = training.add_mutually_exclusive_group()
    continuation.add_argument("--adapt", action="store_true")
    continuation.add_argument("--partial-practice", action="store_true")
    continuation.add_argument("--new-experiences", action="store_true")
    training.add_argument("--skip-warmup", action="store_true")
    training.set_defaults(run=train)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--seed", type=int, default=712930)
    evaluation.add_argument("--worlds", type=positive, default=128)
    evaluation.add_argument("--jobs", type=positive, default=4)
    evaluation.add_argument("--out", type=Path)
    evaluation.set_defaults(run=assess)
    demonstration = commands.add_parser("demo")
    demonstration.add_argument("checkpoint", type=Path)
    demonstration.add_argument("--seed", type=int, default=712930)
    demonstration.add_argument("--jobs", type=positive, default=4)
    demonstration.add_argument("--access", choices=("shared", "ember", "partner", "mixed"), default="mixed")
    demonstration.add_argument("--wav", type=Path)
    demonstration.set_defaults(run=demo)
    for command in (training, evaluation, demonstration):
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

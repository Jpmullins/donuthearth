"""Train, evaluate, or watch a continuing Ember workshop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from .evaluation import evaluation, summarize
from .learning import Ember, batch_frames
from .training import Training
from .workshop import Action, Workshop


def save_checkpoint(path: Path, trainer: Training) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(trainer.snapshot(), temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != "ember-recurrent-v1":
        raise ValueError("Expected a recurrent Ember checkpoint")
    return data


def frozen_model(path: Path, device: torch.device) -> Ember:
    model = Ember().to(device)
    model.load_state_dict(load_checkpoint(path)["weights"])
    return model.eval()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(args: argparse.Namespace) -> None:
    start = perf_counter()
    device = torch.device(args.device)
    trainer = Training.restore(load_checkpoint(args.resume), device) if args.resume else Training(
        args.seed, args.worlds, device
    )
    start_steps = trainer.steps
    end_steps = start_steps + args.steps
    checkpoint = args.out / "ember.pt"
    report_interval = 20
    progress = []
    results = []
    def measure() -> int:
        scores = evaluation(trainer.model, 15, (2101, 2102, 2103, 2104), controls=False)
        trainer.model.train()
        return scores["conditions"]["full"]["all"]["handoffs"]

    try:
        while trainer.steps < end_steps:
            remaining = end_steps - trainer.steps
            worlds = len(trainer.worlds)
            length = min(args.unroll, (remaining + worlds - 1) // worlds)
            rollout, jobs = trainer.collect(length)
            error = trainer.optimize(rollout)
            results.extend(jobs)
            if trainer.updates % report_interval == 0:
                completed = measure()
                entry = {"ticks": trainer.steps, "handoffs_of_60": completed, "next_sense_mse": error}
                progress.append(entry)
                print(f"{trainer.steps:>9,} ticks  {completed:2}/60 development handoffs  "
                      f"sensory prediction error {error:.4f}", flush=True)
                save_checkpoint(checkpoint, trainer)
    except KeyboardInterrupt:
        # Periodic saves are made after complete updates.
        print(f"Training interrupted. Last completed checkpoint: {checkpoint}", flush=True)
        raise
    save_checkpoint(checkpoint, trainer)
    run = {
        "training_ticks": trainer.steps,
        "ticks_this_run": trainer.steps - start_steps,
        "continuing_workshops": len(trainer.worlds),
        "updates": trainer.updates,
        "parameters": sum(parameter.numel() for parameter in trainer.model.parameters()),
        "seconds_through_checkpoint": round(perf_counter() - start, 3),
        "device": device.type,
        "development_progress": progress,
        "last_1000_training_jobs": summarize(results[-1000:]),
        "evaluation": evaluation(trainer.model, 100, (3001, 3002, 3003, 3004)),
    }
    report = args.out / "metrics.json"
    write_json(report, run)
    for condition, counts in run["evaluation"]["conditions"].items():
        scores = counts["all"]
        print(f"{condition:20} {scores['handoffs']:3}/{scores['jobs']} handoffs, "
              f"{scores['spills']} spills, {scores['missed']} missed")
    print(checkpoint.resolve())
    print(report.resolve())


def evaluate(args: argparse.Namespace) -> None:
    model = frozen_model(args.checkpoint, torch.device(args.device))
    report = evaluation(model, args.jobs_per_seed, tuple(args.seeds))
    if args.report:
        write_json(args.report, report)
    else:
        print(json.dumps(report, indent=2))


@torch.inference_mode()
def demo(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = frozen_model(args.checkpoint, device)
    world = Workshop(args.seed, held_out=args.held_out)
    previous = -1
    memory = model.initial_memory(1)
    observation = world.observe()
    finished = 0
    while finished < args.jobs:
        frame = batch_frames([observation], [previous], device)
        logits, _, _, memory = model(frame.unsqueeze(0), memory)
        action = Action(logits.flatten().argmax().item())
        if world.next_job_at is None:
            speech = ""
            if observation.speech is not None:
                bearing = {-1: "left", 0: "ahead", 1: "right"}[observation.speech.bearing]
                speech = f"  hears {observation.speech.payload.decode()!r} from {bearing}"
            print(f"{world.time:4}  {world.lane:+d}  load {observation.load}  "
                  f"sensation {observation.sensation}  {action.name}{speech}")
        observation = world.step(action)
        previous = int(action)
        if world.last_result is not None:
            result = world.last_result
            role = "giver" if result.layout.ember_carries else "receiver"
            print(f"      {result.outcome} in {result.elapsed} ticks as {role}")
            finished += 1


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Enter an integer greater than zero.")
    return result


def main() -> None:
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train")
    training.add_argument("--steps", type=positive_int, default=2_500_000)
    training.add_argument("--worlds", type=positive_int, default=96)
    training.add_argument("--unroll", type=positive_int, default=48)
    training.add_argument("--seed", type=int, default=9)
    training.add_argument("--out", type=Path, default=Path("runs/recurrent-workshop"))
    training.add_argument("--resume", type=Path)
    training.set_defaults(run=train)
    assessment = commands.add_parser("evaluate")
    assessment.add_argument("checkpoint", type=Path)
    assessment.add_argument("--jobs-per-seed", type=positive_int, default=100)
    assessment.add_argument("--seeds", type=int, nargs="+", default=[3001, 3002, 3003, 3004])
    assessment.add_argument("--report", type=Path)
    assessment.set_defaults(run=evaluate)
    demonstration = commands.add_parser("demo")
    demonstration.add_argument("checkpoint", type=Path)
    demonstration.add_argument("--seed", type=int, default=3001)
    demonstration.add_argument("--jobs", type=positive_int, default=4)
    demonstration.add_argument("--held-out", action="store_true")
    demonstration.set_defaults(run=demo)
    for command in (training, assessment, demonstration):
        command.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

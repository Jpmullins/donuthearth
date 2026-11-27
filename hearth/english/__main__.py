"""Train English production from heard workshop interaction and its consequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.__main__ import freeze
from .interaction import assess, consequences, experience, prepare
from .model import Speaker, encode


def load_speaker(path: Path, device: torch.device) -> tuple[Speaker, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "hearth-english-v1":
        raise ValueError("Expected an English speaker checkpoint")
    model = Speaker().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    motor, _ = freeze(args.motor, device)
    brain = load_speaker(args.resume, device)[0] if args.resume else Speaker().to(device)
    initial = assess(motor, brain, device, 32, 124848)
    brain.train()
    data, words = experience(motor, device, args.encounters, args.seed, held_out=not args.new_combinations)
    inputs = torch.from_numpy(data).to(device)
    hearing = encode(words, device)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=0.0017)
    print(f"Gathered {len(words)} utterances heard in continuing workshops", flush=True)
    for step in range(args.listen_steps):
        draw = torch.randint(len(words), (96,), device=device)
        loss = brain.listening_loss(inputs[draw], hearing[draw])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 250 == 0:
            print(f"{step + 1:5} observation updates   byte prediction error {loss.item():.3f}", flush=True)
    heard = assess(motor, brain, device, 96, 124848)
    # Reinforce utterances only with sensed physical consequences in live encounters.
    optimizer = torch.optim.AdamW(brain.parameters(), lr=0.00025)
    active_log = []
    for step in range(args.work_steps):
        body = prepare(motor, device, 96, args.seed + 604701 + step, held_out=not args.new_combinations)
        voices, logp = brain.utter(torch.as_tensor(body.recent(), device=device), sample=True)
        sensed_value, _, _ = consequences(body, voices)
        score = torch.as_tensor(sensed_value, device=device)
        advantage = score - score.mean()
        draw = torch.randint(len(words), (48,), device=device)
        preserve = brain.listening_loss(inputs[draw], hearing[draw])
        loss = -(advantage * logp).mean() + 0.7 * preserve
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 10 == 0:
            active_log.append({"updates": step + 1, "observed_value": float(score.mean())})
            print(f"{step + 1:5} speaking updates      sensed outcome {score.mean().item():.3f}", flush=True)
    final = assess(motor, brain, device, args.eval_worlds, 975441)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-english-v1", "weights": brain.state_dict(),
                "motor_checkpoint": str(args.motor.resolve()), "new_combinations": args.new_combinations},
               args.out / "speaker.pt")
    report = {
        "encounters": args.encounters, "seed": args.seed, "listen_updates": args.listen_steps,
        "speaking_updates": args.work_steps, "new_combinations": args.new_combinations,
        "before_training": initial, "after_listening": heard,
        "through_work": active_log, "fresh_evaluation": final,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final["results"], indent=2))
    print((args.out / "speaker.pt").resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motor", type=Path, default=Path("runs/embodied-optical/ember.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-workshop"))
    parser.add_argument("--encounters", type=int, default=6000)
    parser.add_argument("--listen-steps", type=int, default=1700)
    parser.add_argument("--work-steps", type=int, default=70)
    parser.add_argument("--eval-worlds", type=int, default=192)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--new-combinations", action="store_true",
                        help="Let the previously withheld combination occur in shared work")
    parser.add_argument("--seed", type=int, default=670314)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.encounters, args.listen_steps, args.eval_worlds) < 1 or args.work_steps < 0:
        parser.error("Use positive encounter, listening and evaluation counts, and a nonnegative speaking count")
    if args.evaluate:
        torch.set_num_threads(2)
        device = torch.device(args.device)
        speaker, checkpoint = load_speaker(args.evaluate, device)
        body, _ = freeze(Path(checkpoint["motor_checkpoint"]), device)
        result = assess(body, speaker, device, args.eval_worlds, args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["results"], indent=2))
        return
    run(args)


if __name__ == "__main__":
    main()

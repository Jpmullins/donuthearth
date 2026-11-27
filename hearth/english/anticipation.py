"""Learn what a caregiver's words and gesture predict about the visible bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from hearth.embodied.__main__ import freeze
from hearth.embodied.model import Ember
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, LIGHT_END
from .listen import Listener
from .reference import ReferenceBench, assess


class AnticipatingListener(Listener):
    def __init__(self) -> None:
        super().__init__()
        self.inspect = nn.Sequential(nn.Linear(LIGHT_END + 80, 224), nn.SiLU(),
                                     nn.Linear(224, 224), nn.SiLU(), nn.Linear(224, LIGHT_END))
        nn.init.orthogonal_(self.hearing[-1].weight, gain=0.2)

    def imagine(self, frames: Tensor, spoken: Tensor | None = None) -> Tensor:
        raw = frames[..., :LIGHT_END]
        words = frames[..., FRAME_SIZE:]
        if spoken is None:
            spoken = self.hearing_context(words)
        change = self.inspect(torch.cat((raw, spoken), dim=-1))
        return (raw + change * words.ne(0).any(-1, keepdim=True)).clamp(0, 1)

    def forward(self, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor]) -> tuple:
        return self.move_from(self.imagine(frames), frames, previous, memory)

    def move_from(self, image: Tensor, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor]) -> tuple:
        anticipated = torch.cat((image, frames[..., LIGHT_END:FRAME_SIZE]), dim=-1)
        return Ember.forward(self, anticipated, previous, memory)


def demonstrations(device: torch.device, batches: int, size: int, seed: int,
                   bench=ReferenceBench) -> tuple[Tensor, Tensor]:
    camera, inspection = [], []
    for index in range(batches):
        world = bench(size, seed + index, open_inspection=True, farther=index % 4 == 0)
        rng = np.random.default_rng(seed + index * 7 + 57)
        # Move the observation platform sideways across different openings.
        world.feet += rng.uniform(-1.43, 1.43, size)[:, None]
        before = world.observe()
        rest = np.broadcast_to((0, 0, 0, 1, 0), (size, 5))
        for _ in range(7 + index % 5):
            after, _, _ = world.step(rest)
        camera.append(before)
        inspection.append(after[:, :LIGHT_END])
    return torch.as_tensor(np.concatenate(camera), device=device), torch.as_tensor(np.concatenate(inspection), device=device)


def load_anticipation(path: Path, device: torch.device) -> tuple[AnticipatingListener, dict]:
    learned = torch.load(path, map_location="cpu", weights_only=True)
    if learned.get("format") != "hearth-anticipation-v1":
        raise ValueError("Expected an anticipation checkpoint")
    model = AnticipatingListener().to(device)
    model.load_state_dict(learned["weights"])
    return model.eval(), learned


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    actor = AnticipatingListener().to(device)
    weights, _ = freeze(args.motor, device)
    actor.load_state_dict(weights.state_dict(), strict=False)
    inputs, frames = demonstrations(device, 16, 640, args.seed)
    unseen, observed = demonstrations(device, 3, 480, args.seed + 100003)
    params = list(actor.inspect.parameters()) + list(actor.hearing.parameters())
    pretrain = torch.optim.AdamW(params, lr=0.0016)
    errors = []
    for step in range(args.inspect_steps):
        pick = torch.randint(len(inputs), (192,), device=device)
        anticipated = actor.imagine(inputs[pick])
        future = frames[pick]
        change = (future - inputs[pick, :LIGHT_END]).abs()
        loss = ((anticipated - future).square() * (1 + 7 * change)).mean()
        pretrain.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        pretrain.step()
        if step % 300 == 0 or step + 1 == args.inspect_steps:
            with torch.no_grad():
                validation = (actor.imagine(unseen) - observed).square().mean().item()
            errors.append({"step": step + 1, "mse": validation})
            print(f"{step + 1:5,} watching updates  unseen error {validation:.5f}", flush=True)

    no_prediction_error = (unseen[:, :LIGHT_END] - observed).square().mean().item()
    print(f"Without anticipating, the view error is {no_prediction_error:.5f}", flush=True)
    for parameter in params:
        parameter.requires_grad_(False)
    learner = Training(args.worlds, args.seed + 1883, 0, device)
    learner.agent = actor
    learner.teacher.load_state_dict(actor.perception.state_dict())
    learner.optim = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=0.00027, eps=1e-5)
    learner.memory = actor.start(args.worlds)
    learner.world = ReferenceBench(args.worlds, args.seed + 441)
    before_body_training = assess(actor, 112, 652129)
    history = []
    args.out.mkdir(parents=True, exist_ok=True)
    while learner.frames < args.ticks:
        length = min(40, (args.ticks - learner.frames + args.worlds - 1) // args.worlds)
        batch, _ = learner.gather(length)
        learner.train_batch(batch)
        if learner.updates % 18 == 0 or learner.frames >= args.ticks:
            result = assess(actor, 96, 651822, controls=False)["normal"]
            history.append({"ticks": learner.frames, **result})
            print(f"{learner.frames:>9,} ticks  {result['correct_grips']}/96 correct grips, {result['repairs']} repairs",
                  flush=True)
            torch.save({"format": "hearth-anticipation-v1", "weights": actor.state_dict(), "ticks": learner.frames,
                        "inspection_updates": args.inspect_steps}, args.out / "ember.pt")
    report = {"seed": args.seed, "observation_encounters": len(inputs), "future_view_error": errors,
              "current_view_error": no_prediction_error, "before_body_training": before_body_training,
              "development": history, "matched_opening_jobs": assess(actor, args.evaluate_worlds, 847758)}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motor", type=Path, default=Path("runs/embodied-optical/ember.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-attention"))
    parser.add_argument("--inspect-steps", type=int, default=2400)
    parser.add_argument("--ticks", type=int, default=1800000)
    parser.add_argument("--worlds", type=int, default=192)
    parser.add_argument("--evaluate-worlds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=113192)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.inspect_steps, args.ticks, args.worlds, args.evaluate_worlds) <= 0:
        parser.error("Use positive training and evaluation counts")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()

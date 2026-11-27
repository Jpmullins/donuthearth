"""Learn to move and grip on the rack before any language examples arrive."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import Ember, muscle_drives
from hearth.embodied.train import Training
from .inventory import InventoryBench


class SilentRack(InventoryBench):
    def __init__(self, count: int, seed: int, *, close_start: bool = False, manual_supply: bool = False,
                 blocked_supply: bool = False) -> None:
        self.close_start = close_start
        super().__init__(count, seed, access="shared", quiet=True, open_inspection=True,
                         manual_supply=manual_supply, blocked_supply=blocked_supply)

    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=np.bool_)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench and self.close_start and self.clock < 5000:
            self.centers[mask] *= 0.74

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        self.connected[first_grip] = nearest[first_grip]

    def observe(self) -> np.ndarray:
        return self.physical_view()


def load_motor(path: Path, device: torch.device) -> tuple[Ember, int]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-silent-rack-v1":
        raise ValueError("Expected a silent rack motor checkpoint")
    body = Ember().to(device)
    body.load_state_dict(saved["weights"])
    return body.eval(), saved["ticks"]


@torch.inference_mode()
def evaluate(body: Ember, device: torch.device, seed: int, count: int = 192) -> dict:
    room = SilentRack(count, seed)
    view = room.observe()
    memory = body.start(count)
    previous = torch.full((count, 5), -1, dtype=torch.long, device=device)
    completed = np.zeros(count, np.bool_)
    repaired = np.zeros(count, np.bool_)
    correct_grip = np.zeros(count, np.bool_)
    while not completed.all():
        motors, _, _, memory = body(torch.as_tensor(view, device=device)[None], previous[None], memory)
        previous = muscle_drives(motors[0].argmax(dim=-1))
        view, _, audit = room.step(previous.cpu().numpy())
        finished = audit["done"] & ~completed
        repaired[finished] = audit["finished"][finished]
        correct_grip[finished] = audit["grip"][finished] == 1
        completed |= finished
    return {"jobs": count, "repairs": int(repaired.sum()), "correct_first_grips": int(correct_grip.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=320)
    parser.add_argument("--ticks", type=int, default=7_600_000)
    parser.add_argument("--seed", type=int, default=720051)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.worlds, args.ticks) <= 0:
        parser.error("Choose positive counts")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner = Training(args.worlds, args.seed, 0, device)
    learner.world = SilentRack(args.worlds, args.seed + 4907, close_start=True)
    args.out.mkdir(parents=True, exist_ok=True)
    while learner.frames < args.ticks:
        batch, _ = learner.gather(32)
        learner.train_batch(batch)
        if learner.updates % 160 == 0 or learner.frames >= args.ticks:
            score = evaluate(learner.agent, device, args.seed + 27670)
            print(f"{learner.frames:,} ticks  {score}", flush=True)
            torch.save({"format": "hearth-silent-rack-v1", "weights": learner.agent.state_dict(),
                        "ticks": learner.frames, "seed": args.seed}, args.out / "body.pt")


if __name__ == "__main__":
    main()

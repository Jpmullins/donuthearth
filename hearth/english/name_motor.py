"""Continue body practice with the view of a spool retained from an earlier showing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.world import FRAME_SIZE, LIGHT_CHANNELS, LIGHT_END, RAYS
from .delivery_body import CarryPractice, DeliveryPractice, practice_body
from .name_hearing import NAME_WIDTH
from .name_sight import load_name_sight
from .name_world import illuminate


class RememberedPractice(DeliveryPractice):
    def __init__(self, count, seed, sight, device, *, mixed=0.0):
        self.model, self.device, self.mixed = sight, device, mixed
        self.remembered = torch.zeros(count, NAME_WIDTH, device=device)
        self.marked_practice = np.zeros(count, dtype=bool)
        self.history = None
        super().__init__(count, seed, rest=0.20 if mixed else 0.0, late_tray=True)

    @torch.no_grad()
    def _next_jobs(self, mask):
        super()._next_jobs(mask)
        if not self.resting_bench or not mask.any():
            return
        row = np.flatnonzero(mask)
        view = self.physical_view()[mask]
        rays = self.body_position[mask, None] + self.offsets
        illuminate(view[:, :LIGHT_END].reshape(len(row), RAYS, LIGHT_CHANNELS), rays, self.centers[row, self.fault_site[mask]])
        camera = torch.from_numpy(view).to(self.device)[:, None].expand(-1, 3, -1)
        objects, bright, _ = self.model(camera)
        self.remembered[row] = self.model.saw(objects, bright)
        self.marked_practice[mask] = self.marker_random.random(len(row)) < self.mixed
        for i in row:
            self.centers[i] = np.roll(self.centers[i], self.marker_random.integers(1, self.fitting_count))

    @torch.no_grad()
    def observe(self):
        view = super().observe()
        event = torch.from_numpy(view[:, :FRAME_SIZE]).to(self.device)
        if self.history is None:
            self.history = event[:, None].expand(-1, 3, -1)
        else:
            self.history = torch.cat((self.history[:, 1:], event[:, None]), dim=1)
        objects, _, _ = self.model(self.history)
        aimed = self.model.find(objects, self.remembered).softmax(-1).cpu().numpy()
        aimed[self.waiting] = 0
        row = ~self.marked_practice
        view[row, FRAME_SIZE:FRAME_SIZE + RAYS] = aimed[row]
        return view


@torch.inference_mode()
def validate(body, sight, seed: int, device) -> int:
    room = RememberedPractice(144, seed, sight, device)
    frame = room.observe()
    state = body.start(room.count)
    before = torch.full((room.count, 5), -1, dtype=torch.long, device=device)
    done = np.zeros(room.count, dtype=bool)
    completed = np.zeros_like(done)
    while not done.all():
        raw = torch.from_numpy(frame).to(device)
        before, state = body.carry(raw[:, :FRAME_SIZE], raw[:, FRAME_SIZE:].reshape(-1, 2, RAYS), before, state)
        frame, _, report = room.step(before.cpu().numpy())
        completed |= report["right_delivery"] & ~done
        done |= report["done"]
    return int(completed.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--sight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--worlds", type=int, default=224)
    parser.add_argument("--ticks", type=int, default=1700000)
    parser.add_argument("--seed", type=int, default=2865901)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    sight = load_name_sight(args.sight, device)
    trainer = CarryPractice(args.worlds, args.seed, args.body, device, resume=True)
    trainer.world = RememberedPractice(args.worlds, args.seed + 8533, sight, device, mixed=0.32)
    for group in trainer.optim.param_groups:
        group["lr"] = 0.00017
    seed = args.seed + 62895
    print(f"After rearrangement before further motor practice: {validate(trainer.agent, sight, seed, device)}/144", flush=True)
    practice_body(trainer, args, device, validate=lambda body: validate(body, sight, seed, device))


if __name__ == "__main__":
    main()

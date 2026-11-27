"""Learn to carry a spool and open the jaw over a separate visual target."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from hearth.embodied.model import muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, LIGHT_END, RAYS
from .delivery_world import DeliveryRack
from .work_body import WorkBody, WorkPerception, load_work_body


class CarryPerception(WorkPerception):
    def __init__(self) -> None:
        super().__init__()
        self.destination = nn.Sequential(nn.Linear(RAYS, 64), nn.SiLU(), nn.Linear(64, 80))

    def forward(self, senses: Tensor) -> Tensor:
        prefix = senses[..., :FRAME_SIZE + RAYS]
        perceived = super().forward(prefix)
        if senses.size(-1) == FRAME_SIZE + 2 * RAYS:
            perceived = perceived + self.destination(senses[..., FRAME_SIZE + RAYS:])
        return perceived


class CarryBody(WorkBody):
    def __init__(self) -> None:
        super().__init__()
        self.perception = CarryPerception()

    def carry(self, physical: Tensor, focus: Tensor, previous: Tensor, memory):
        senses = torch.cat((physical, focus.flatten(1)), dim=-1)
        scores, _, _, memory = self(senses[None], previous[None], memory)
        return muscle_drives(scores[0].argmax(-1)), memory


def load_carry_body(path: Path, device: torch.device) -> CarryBody:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-carry-body-v1":
        raise ValueError("Expected Ember's learned carrying body")
    body = CarryBody().to(device)
    body.load_state_dict(saved["weights"])
    return body.eval()


class QuietDelivery(DeliveryRack):
    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=bool)


class DeliveryPractice(QuietDelivery):
    def __init__(self, count: int, seed: int, *, rest: float = 0.0, late_tray: bool = False) -> None:
        self.marker_random = np.random.default_rng(seed + 5426)
        self.rest = rest
        self.late_tray = late_tray
        self.waiting = np.zeros(count, dtype=bool)
        self.reveal_tray_at = np.zeros(count, dtype=np.int64)
        self.reveal_delay = np.zeros(count, dtype=np.int64)
        self.marker_shift = np.zeros((count, 2), dtype=np.float32)
        super().__init__(count, seed, quiet=True, after_drop=0, decision_model=None, caregiver=None)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            count = mask.sum()
            if not count:
                return
            self.waiting[mask] = self.marker_random.random(count) < self.rest
            self.deadline[mask] = np.where(self.waiting[mask], 28, 83)
            # Each practice encounter opens with new spools set out and a centered staging area.
            position = self.marker_random.uniform(-0.45, 0.45, count)
            self.feet[mask] += (position - self.body_position[mask])[:, None]
            self.reveal_delay[mask] = self.marker_random.choice((0, 0, 0, 8, 13), size=count) if self.late_tray else 0
            self.reveal_tray_at[mask] = np.where(self.reveal_delay[mask] > 0, self.deadline[mask] + self.clock + 1, self.clock)
            self.marker_shift[mask] = self.marker_random.uniform(-0.08, 0.08, (count, 2))

    def observe(self) -> np.ndarray:
        physical = self.physical_view()
        indices = np.arange(self.count)
        target = self.centers[indices, self.fault_site]
        destination = self.trays[indices, self.wanted_tray]
        around = self.body_position[:, None] + self.offsets[None, :]
        desired = np.stack((target, destination), axis=1)
        error = abs(desired[:, :, None] + self.marker_shift[:, :, None] - around[:, None, :])
        reflection = (1 - error / 0.75).clip(min=0)
        reflection /= reflection.sum(2, keepdims=True).clip(min=0.001)
        reflection[self.waiting] = 0
        reflection[self.clock < self.reveal_tray_at, 1] = 0
        return np.concatenate((physical, reflection.reshape(self.count, -1)), axis=1).astype(np.float32)

    def step(self, drives: np.ndarray):
        rows = np.arange(self.count)
        requested = self.fault_site.copy()
        wanted_tray = self.wanted_tray.copy()
        to_spool = self.centers[rows, requested].copy()
        to_tray = self.trays[rows, wanted_tray].copy()
        before = self.body_position.copy()
        carrying = self.carrying.copy()
        resting = self.waiting.copy()
        tray_revealed = self.clock >= self.reveal_tray_at
        sensed, reward, audit = super().step(drives)
        pickup = self.just_picked >= 0
        first_pickup = pickup & (carrying < 0)
        requested_pickup = first_pickup & (self.just_picked == requested)
        after = self.body_position
        correct_cargo = carrying == requested
        carried_wrong = (carrying >= 0) & ~correct_cargo
        target = np.where(correct_cargo, to_tray, to_spool)
        approach = np.abs(before - target) - np.abs(after - target)
        approach = np.where(correct_cargo & ~tray_revealed, -0.45 * np.abs(after - before), approach)
        approach = np.where(carried_wrong, 0, approach)
        reward += 1.06 * approach + 0.33 * requested_pickup - 0.23 * (first_pickup & ~requested_pickup)
        reward += 0.13 * (correct_cargo & ~tray_revealed)
        reward -= 0.06 * carried_wrong
        dropped = self.just_dropped >= 0
        right = audit["finished"] & (self.placed_spool == requested) & (self.placed_tray == wanted_tray)
        reward += 2.4 * right - 2.4 * (audit["finished"] & ~right) - 0.28 * (dropped & ~right & ~carried_wrong)
        reward += 0.14 * (dropped & carried_wrong & ~audit["finished"])
        reward[resting] = -0.014 - (0.50 * abs(sensed[resting, LIGHT_END + 3]) + 0.21 * sensed[resting, LIGHT_END + 4])
        delayed = requested_pickup & (self.reveal_delay > 0) & ~tray_revealed
        self.reveal_tray_at[delayed] = self.clock + self.reveal_delay[delayed]
        audit["right_delivery"] = right
        return sensed, reward, audit


class CarryPractice(Training):
    def __init__(self, count: int, seed: int, work_body: Path, device: torch.device, *, resume: bool = False) -> None:
        super().__init__(count, seed, 0, device)
        if resume:
            self.agent = load_carry_body(work_body, device).train()
        else:
            earlier = load_work_body(work_body, device)
            self.agent = CarryBody().to(device)
            self.agent.load_state_dict(earlier.state_dict(), strict=False)
        self.teacher = deepcopy(self.agent.perception).requires_grad_(False)
        self.optim = torch.optim.Adam(self.agent.parameters(), lr=0.00038 if resume else 0.00062, eps=1e-5)
        self.memory = self.agent.start(count)
        self.world = DeliveryPractice(count, seed + 44243, rest=0.18, late_tray=True)


@torch.inference_mode()
def check(body: CarryBody, seed: int, count: int, device: torch.device, *, quiet: bool = False, late: bool = False) -> dict:
    world = DeliveryPractice(count, seed, late_tray=late)
    samples = world.observe()
    memory = body.start(count)
    earlier = torch.full((count, 5), -1, dtype=torch.long, device=device)
    done = np.zeros(count, dtype=bool)
    correct, delivered, picked, regripped = (done.copy() for _ in range(4))
    while not done.all():
        raw = torch.from_numpy(samples).to(device)
        focus = raw[:, FRAME_SIZE:].reshape(count, 2, RAYS)
        if quiet:
            focus = torch.zeros_like(focus)
        earlier, memory = body.carry(raw[:, :FRAME_SIZE], focus, earlier, memory)
        samples, _, audit = world.step(earlier.cpu().numpy())
        picked |= (world.carrying == world.fault_site) & ~done
        regripped |= (world.just_dropped >= 0) & (world.placed_at < 0) & ~done
        correct |= audit["right_delivery"] & ~done
        delivered |= audit["finished"] & ~done
        done |= audit["done"]
    return {"jobs": count, "picked_wanted_spool": int(picked.sum()), "placed_in_a_tray": int(delivered.sum()),
            "filled_order": int(correct.sum()), "dropped_on_rail": int(regripped.sum())}


def practice_body(trainer: CarryPractice, args, device: torch.device, validate=None) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed + 609016
    scores = []
    best = -1.0
    while trainer.frames < args.ticks:
        sequence, _ = trainer.gather(32)
        trainer.train_batch(sequence)
        if trainer.updates == 1 or trainer.updates % 45 == 0 or trainer.frames >= args.ticks:
            full = check(trainer.agent, seed, 160, device)
            subsequent = check(trainer.agent, seed + 87955, 160, device, late=True)
            result = {"ticks": trainer.frames, "together": full, "destination_later": subsequent}
            scores.append(result)
            if validate is not None:
                correct = validate(trainer.agent)
                result["guided_validation"] = correct
                quality = correct + 0.15 * (full["filled_order"] + subsequent["filled_order"])
            else:
                quality = full["filled_order"] + subsequent["filled_order"]
            print(result, flush=True)
            if quality > best:
                best = quality
                torch.save({"format": "hearth-carry-body-v1", "weights": trainer.agent.state_dict(), "ticks": trainer.frames,
                            "seed": args.seed}, args.out / "body.pt")
    body = load_carry_body(args.out / "body.pt", device)
    fresh = seed + 6259875
    report = {"learning": scores, "simultaneous": check(body, fresh, 220, device),
              "destination_later": check(body, fresh + 998, 220, device, late=True),
              "without_targets": check(body, fresh, 220, device, quiet=True)}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "learning"}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=666142)
    parser.add_argument("--worlds", type=int, default=320)
    parser.add_argument("--ticks", type=int, default=6_400_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.worlds, args.ticks) < 1:
        parser.error("Choose positive training counts")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    trainer = CarryPractice(args.worlds, args.seed, args.body, device, resume=args.resume)
    practice_body(trainer, args, device)


if __name__ == "__main__":
    main()

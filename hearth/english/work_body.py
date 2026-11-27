"""Practice moving visual attention into contact and holding a fitting for Mara."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from hearth.embodied.model import Ember, Perception, muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, HEARING_END, LIGHT_END, RAYS
from .experience_motor import load_motor
from .inventory import InventoryBench, RADII


class WorkPerception(Perception):
    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(RAYS, 64), nn.SiLU(), nn.Linear(64, 80))

    def forward(self, senses: Tensor) -> Tensor:
        body = super().forward(senses[..., :FRAME_SIZE])
        if senses.size(-1) == FRAME_SIZE:
            return body
        return body + self.attention(senses[..., FRAME_SIZE:])


class WorkBody(Ember):
    """An existing body whose movements can now be guided by visual attention."""

    def __init__(self) -> None:
        super().__init__()
        self.perception = WorkPerception()

    def drive(self, physical: Tensor, attention: Tensor, previous: Tensor, memory):
        senses = torch.cat((physical, attention), dim=-1)
        motors, _, _, memory = self(senses[None], previous[None], memory)
        return muscle_drives(motors[0].argmax(-1)), memory


def load_work_body(path: Path, device: torch.device) -> WorkBody:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-work-body-v1":
        raise ValueError("Expected Ember's attention-guided body checkpoint")
    body = WorkBody().to(device)
    body.load_state_dict(saved["weights"])
    return body.eval()


class MarkedWork(InventoryBench):
    """An instructor marks the fitting on which a real repair can be practiced."""

    def __init__(self, count: int, seed: int, *, waiting: float = 0.0, setup_ticks: int = 0) -> None:
        self.practice_rng = np.random.default_rng(seed + 9874)
        self.waiting = waiting
        self.setup_ticks = setup_ticks
        self.tool_ready = np.zeros(count, dtype=np.int64)
        self.at_rest = np.zeros(count, dtype=bool)
        self.attention = np.zeros((count, RAYS), dtype=np.float32)
        self.scatter = np.full(count, 0.10, dtype=np.float32)
        self.retinal_offset = np.zeros(count, dtype=np.float32)
        super().__init__(count, seed, access="partner", quiet=True)

    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=bool)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            self.at_rest[mask] = self.practice_rng.random(mask.sum()) < self.waiting
            self.partner_site[mask] = self.fault_site[mask]
            self.tool_ready[mask] = self.practice_rng.integers(self.setup_ticks + 1, size=mask.sum())
            self.tool[mask] = np.where(self.tool_ready[mask] == 0, self.fault[mask], -1)
            self.deadline[mask] = np.where(self.at_rest[mask], 40, 66)
            self.partner_site[mask & self.at_rest] = -1
            self.tool[mask & self.at_rest] = -1
            working = np.flatnonzero(mask & ~self.at_rest)
            self.marked[working, self.fault_site[working]] = True
            self.retinal_offset[mask] = self.practice_rng.uniform(-0.12, 0.12, mask.sum())
            self.scatter[mask] = self.practice_rng.uniform(0.10, 0.44, mask.sum())

    def observe(self) -> np.ndarray:
        physical = self.physical_view()
        rays = self.body_position[:, None] + self.offsets[None, :]
        distance = abs(rays[:, :, None] - self.centers[:, None, :])
        reflection = (1 - distance / (RADII[self.sizes] + 0.15)[:, None]).clip(min=0)
        caught = np.max(reflection * self.marked[:, None, :], axis=-1).astype(np.float32)
        self.distance_from_mark = (caught * self.offsets).sum(1) / caught.sum(1).clip(min=0.01)
        # A fading marker can leave the field of view. Continue grading from the last
        # side on which it appeared until the optics see it again.
        previous = getattr(self, "last_side", self.distance_from_mark)
        self.distance_from_mark = np.where(caught.any(1), self.distance_from_mark, np.sign(previous) * 2.45)
        self.last_side = self.distance_from_mark
        focus = (1 - abs(self.offsets - self.distance_from_mark[:, None] - self.retinal_offset[:, None]) /
                 (0.28 + self.scatter[:, None])).clip(min=0)
        distract = reflection.max(axis=-1) * (0.08 * self.scatter[:, None])
        caught = focus + distract
        self.attention = (caught / caught.sum(1, keepdims=True).clip(min=0.001)).astype(np.float32)
        self.attention[self.at_rest] = 0
        return np.concatenate((physical, self.attention), axis=1)

    def step(self, drives: np.ndarray):
        old_distance = abs(self.distance_from_mark)
        waiting = self.at_rest.copy()
        prepared = ~waiting & (self.age >= self.tool_ready)
        self.tool[prepared] = self.fault[prepared]
        samples, reward, audit = super().step(drives)
        distance = abs(self.distance_from_mark)
        approach = (old_distance - distance).clip(-0.22, 0.22)
        pressure = samples[:, LIGHT_END + 5]
        contact = pressure * np.exp(-4 * distance)
        operating = samples[:, HEARING_END].clip(max=0.15)
        knocking = samples[:, HEARING_END + 1]
        work = 0.90 * approach - 0.018 * distance + 0.10 * contact + 0.5 * operating - 0.09 * knocking
        rest = -0.54 * abs(samples[:, LIGHT_END + 3]) - 0.25 * samples[:, LIGHT_END + 4]
        reward += np.where(waiting, rest, work)
        return samples, reward, audit


class WorkPractice(Training):
    def __init__(self, count: int, seed: int, body: Path, device: torch.device, *, resume: bool = False,
                 setup_ticks: int = 0) -> None:
        super().__init__(count, seed, 0, device)
        if resume:
            self.agent = load_work_body(body, device).train()
        else:
            earlier, _ = load_motor(body, device)
            self.agent = WorkBody().to(device)
            self.agent.load_state_dict(earlier.state_dict(), strict=False)
        self.teacher = deepcopy(self.agent.perception).requires_grad_(False)
        self.optim = torch.optim.Adam(self.agent.parameters(), lr=0.00054, eps=1e-5)
        self.memory = self.agent.start(count)
        self.world = MarkedWork(count, seed + 95813, waiting=0.24, setup_ticks=setup_ticks)
        self.world.observe()


@torch.inference_mode()
def assess(body: WorkBody, seed: int, count: int, device: torch.device, *, quiet: bool = False,
           setup_ticks: int = 0) -> dict:
    room = MarkedWork(count, seed, setup_ticks=setup_ticks)
    samples = room.observe()
    memory = body.start(count)
    previous = torch.full((count, 5), -1, dtype=torch.long, device=device)
    done = np.zeros(count, dtype=bool)
    fixed = done.copy()
    grip = done.copy()
    elapsed = np.zeros(count, dtype=int)
    closed = np.zeros(count, dtype=bool)
    while not done.all():
        trace = torch.from_numpy(samples).to(device)
        attention = trace[:, FRAME_SIZE:]
        if quiet:
            attention = torch.zeros_like(attention)
        previous, memory = body.drive(trace[:, :FRAME_SIZE], attention, previous, memory)
        samples, _, outcome = room.step(previous.cpu().numpy())
        closed |= ~done & (samples[:, LIGHT_END + 4] > 0.42)
        ending = outcome["done"] & ~done
        fixed[ending] = outcome["finished"][ending]
        grip[ending] = outcome["grip"][ending] == 1
        elapsed[ending] = outcome["age"][ending]
        done |= ending
    return {"jobs": count, "repairs": int(fixed.sum()), "correct_first_grips": int(grip.sum()), "closed_jaw": int(closed.sum()),
            "repair_ticks": float(np.median(elapsed[fixed])) if fixed.any() else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an attention-guided body through further practice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=614835)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--ticks", type=int, default=2_900_000)
    parser.add_argument("--setup-ticks", type=int, default=0, help="Vary how long Mara spends preparing the tool")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.worlds, args.ticks) < 1:
        parser.error("Choose a positive number of workshops and training ticks")
    if not 0 <= args.setup_ticks <= 44:
        parser.error("Choose a setup interval supported by the workbench")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    trainer = WorkPractice(args.worlds, args.seed, args.body, device, resume=args.resume, setup_ticks=args.setup_ticks)
    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed + 150677
    progress = [{"ticks": 0, **assess(trainer.agent, seed, 160, device)}]
    print(progress[-1], flush=True)
    while trainer.frames < args.ticks:
        sequence, _ = trainer.gather(32)
        trainer.train_batch(sequence)
        if trainer.updates % 40 == 0 or trainer.frames >= args.ticks:
            result = {"ticks": trainer.frames, **assess(trainer.agent, seed, 160, device)}
            progress.append(result)
            print(result, flush=True)
            torch.save({"format": "hearth-work-body-v1", "weights": trainer.agent.state_dict(),
                        "ticks": trainer.frames, "seed": args.seed}, args.out / "body.pt")
    fresh = seed + 5834917
    result = {"practice": progress, "independent": assess(trainer.agent, fresh, 240, device),
              "varying_setup": assess(trainer.agent, fresh, 240, device, setup_ticks=max(28, args.setup_ticks)),
              "without_focus": assess(trainer.agent, fresh, 240, device, quiet=True)}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "practice"}, flush=True)


if __name__ == "__main__":
    main()

"""Practice repairs alongside physically finding and using a supply station."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.train import Training
from .care_world import CareRack
from .experience_motor import SilentRack, load_motor


class SupplyPractice(SilentRack):
    def __init__(self, count: int, seed: int, *, blocked: bool = False) -> None:
        super().__init__(count, seed, manual_supply=True, blocked_supply=blocked)
        distance = np.interp(np.abs(self.dispenser_x), (1.45, 2.08), (1.88, 2.22))
        self.dispenser_x[:] = np.copysign(distance, self.dispenser_x)


class AssistancePractice(CareRack):
    """Practice staying at a closed port while the partner walks over to help."""

    def __init__(self, count: int, seed: int, *, blocked: bool = False) -> None:
        practice = np.random.default_rng(seed + 8133)
        self.after_contact = practice.integers(0, 12, count)
        self.grip_seen = np.full(count, -100, dtype=np.int64)
        self.help_until = np.full(count, -1, dtype=np.int64)
        super().__init__(count, seed, assisted=True, access="shared", blocked_supply=blocked,
                         caregiver=None, decision_model=None)
        self.activities = np.asarray(self.activities, dtype="U6")

    def _partner_speech(self) -> None:
        heard_grip = (self.pump_contact > 0) & (self.grip_seen < self.clock - 50)
        self.grip_seen[heard_grip] = self.clock
        due = self.grip_seen + self.after_contact == self.clock
        self.help_until[due] = self.clock + 40
        helping = self.help_until > self.clock
        self.activities[:] = np.where(helping, "supply", "work")
        self.partner_site[:] = self.fault_site
        self.tool[:] = np.where(helping, -1, self.fault)


class ApproachPractice(CareRack):
    """Practice finding the port while the repair partner may be occupied elsewhere."""

    def __init__(self, count: int, seed: int, *, blocked: bool = False) -> None:
        options = np.random.default_rng(seed + 76031)
        self.help_with_repair = options.random(count) < 0.60
        super().__init__(count, seed, assisted=False, access="ember", screened_port=True,
                         blocked_supply=blocked, caregiver=None, decision_model=None)

    def _partner_speech(self) -> None:
        self.activities[:] = np.where(self.help_with_repair, "work", "wait")
        self.partner_site[:] = np.where(self.help_with_repair, self.fault_site, -1)
        self.tool[:] = np.where(self.help_with_repair, self.fault, -1)


@torch.inference_mode()
def evaluate(body, device: torch.device, seed: int, *, blocked: bool, count: int = 160,
             assisted: bool = False, approach: bool = False) -> dict:
    practice = ApproachPractice if approach else AssistancePractice if assisted else SupplyPractice
    room = practice(count, seed, blocked=blocked)
    previous = torch.full((count, 5), -1, device=device, dtype=torch.long)
    memory = body.start(count)
    senses = room.observe()
    arrival = np.full(count, -1, dtype=np.int64)
    use = np.zeros(count, dtype=bool)
    repairs = 0
    discomfort = 0.0
    for tick in range(420):
        motors, _, _, memory = body(torch.as_tensor(senses, device=device)[None], previous[None], memory)
        previous = muscle_drives(motors[0].argmax(-1))
        reserve = room.reserve.copy()
        senses, _, audit = room.step(previous.cpu().numpy())
        contact = room.pump_contact.astype(bool)
        arrival[contact & (arrival < 0)] = tick
        use |= room.reserve > reserve + 0.05
        repairs += int(audit["finished"].sum())
        discomfort += float(room.sensation.mean())
    return {"lives": count, "contacted": int((arrival >= 0).sum()), "replenished": int(use.sum()),
            "median_first_contact": float(np.median(arrival[arrival >= 0])) if np.any(arrival >= 0) else None,
            "mean_sensation": discomfort / 420, "repairs": repairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--ticks", type=int, default=6_400_000)
    parser.add_argument("--seed", type=int, default=385640)
    lessons = parser.add_mutually_exclusive_group()
    lessons.add_argument("--assisted", action="store_true", help="Practice maintaining contact while a helper walks over")
    lessons.add_argument("--approach", action="store_true", help="Practice reaching the port from the shared workshop")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.worlds, args.ticks) <= 0:
        parser.error("Choose positive training counts")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner = Training(args.worlds, args.seed, 0, device)
    initialized, _ = load_motor(args.body, device)
    learner.agent.load_state_dict(initialized.state_dict())
    learner.teacher.load_state_dict(learner.agent.perception.state_dict())
    practice = ApproachPractice if args.approach else AssistancePractice if args.assisted else SupplyPractice
    learner.world = practice(args.worlds, args.seed + 613)
    destination = learner.world.dispenser_x.copy()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate_lesson = {"assisted": args.assisted, "approach": args.approach}
    before = evaluate(learner.agent, device, args.seed + 99163, blocked=False, **evaluate_lesson)
    print("Before supply practice", before, flush=True)
    while learner.frames < args.ticks:
        proximity = 1 if args.assisted or args.approach else min(1, 0.57 + 1.1 * learner.frames / args.ticks)
        learner.world.dispenser_x[:] = destination * proximity
        batch, _ = learner.gather(40)
        learner.train_batch(batch)
        if learner.updates % 90 == 0 or learner.frames >= args.ticks:
            later = evaluate(learner.agent, device, args.seed + 99163, blocked=False, count=88, **evaluate_lesson)
            print(f"{learner.frames:,} ticks", later, flush=True)
            torch.save({"format": "hearth-silent-rack-v1", "weights": learner.agent.state_dict(),
                        "ticks": learner.frames, "seed": args.seed, "supply_practice": True,
                        "assisted_practice": args.assisted, "approach_practice": args.approach}, args.out / "body.pt")
    scores = {"before_training": before,
              "station_open": evaluate(learner.agent, device, args.seed + 99163, blocked=False, **evaluate_lesson),
              "flow_blocked": evaluate(learner.agent, device, args.seed + 99163, blocked=True, **evaluate_lesson)}
    (args.out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores, flush=True)


if __name__ == "__main__":
    main()

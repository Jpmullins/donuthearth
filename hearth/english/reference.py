"""A shared bench where words and the caregiver's pointing light must be combined."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, PARTNER_SEES, RAYS
from .listen import Listener, ListeningWorld, load_listener
from .world import CONDITIONS, Heard


REQUESTS = (
    "Hold {referent}. It is {fault}.",
    "Can you grip {referent}? It is {fault}.",
    "{referent} is {fault}. Hold it steady.",
)
UNHEARD_REQUEST = "Please hold {referent} steady. It is {fault}."


class ReferenceBench(ListeningWorld):
    def __init__(self, count: int, seed: int, *, quiet: bool = False, word_swap: bool = False,
                 light_swap: bool = False, new_request: bool = False, farther: bool = False,
                 simple_fault: bool = False, open_inspection: bool = False,
                 access: str = "partner", mute_ember: bool = False,
                 manual_supply: bool = False, blocked_supply: bool = False) -> None:
        self.pointed = np.zeros(count, np.int64)
        self.connected = np.full(count, -1, np.int64)
        self.reference_rng = np.random.default_rng(seed + 380417)
        self.word_swap, self.light_swap, self.new_request = word_swap, light_swap, new_request
        self.farther, self.simple_fault = farther, simple_fault
        self.open_inspection = open_inspection
        self.opening_bench = True
        self.resting_bench = False
        super().__init__(count, seed, access=access, hold=False, quiet=quiet, mute_ember=mute_ember,
                         manual_supply=manual_supply, blocked_supply=blocked_supply)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        # During base construction the requested viewpoint has yet to be installed.
        if self.opening_bench:
            self.opening_bench = False
            return
        self.resting_bench = True
        count = int(mask.sum())
        if not count:
            return
        self.colors[mask] = self.colors[mask, :1]
        self.connected[mask] = -1
        self.pointed[mask] = self.reference_rng.integers(0, 2, count)
        if self.farther:
            self.centers[mask] *= 1.27
        if self.simple_fault:
            self.fault[mask] = 0
        if self.open_inspection:
            self.partner_site[mask] = self.fault_site[mask]
            self.tool[mask] = self.fault[mask]

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        # The hose attaches to the fitting Ember actually grips. It stays there for this repair window.
        self.connected[first_grip] = nearest[first_grip]
        self.partner_site[first_grip] = nearest[first_grip]
        self.tool[first_grip] = self.fault[first_grip]

    def _visible_faults(self) -> np.ndarray:
        if not self.open_inspection:
            return super()._visible_faults()
        seam = self.centers[np.arange(self.count), self.partner_site.clip(min=0)]
        reached = np.abs(self.partner_x - seam) < 0.10
        return self.active & (self.partner_site >= 0) & (self.age >= 4) & reached

    def _caregiver_words(self, index: int) -> bytes | None:
        if self.access[index] != PARTNER_SEES:
            return None
        proximal = (self.pointed[index] == self.fault_site[index]) != self.word_swap
        referent = "this one" if proximal else "the other one"
        pattern = UNHEARD_REQUEST if self.new_request else REQUESTS[self.talk.integers(len(REQUESTS))]
        phrase = pattern.format(referent=referent, fault=CONDITIONS[self.fault[index]])
        return (phrase[0].upper() + phrase[1:]).encode()

    def _caregiver_turns(self) -> np.ndarray:
        interval = np.where(self.access == PARTNER_SEES, 15, 5)
        return self.active & (self.connected < 0) & (self.age % interval == 0)

    def _partner_speech(self) -> None:
        self.delivered = self.replies
        self.replies = [None] * self.count
        if self.resting_bench:
            for i in np.flatnonzero(self._caregiver_turns()):
                phrase = self._caregiver_words(i)
                if phrase is not None:
                    self.delivered[i] = Heard("caregiver", phrase)
        for i, message in enumerate(self.delivered):
            if message is not None and not self.quiet:
                raw = np.frombuffer(message.content, dtype=np.uint8)
                self.heard[i].fill(0)
                self.heard[i, :len(raw)] = raw
                self.hearing_time[i] = self.clock
        self.heard[self.clock - self.hearing_time > 23] = 0

    @property
    def lamp(self) -> np.ndarray:
        return self.centers[np.arange(self.count), self.pointed ^ int(self.light_swap)]

    def physical_view(self) -> np.ndarray:
        samples = super().physical_view()
        rays = self.body_position[:, None] + self.offsets[None, :]
        beam = np.maximum(0, 1 - np.abs(rays - self.lamp[:, None]) / 0.58)
        beam *= (self.active & (self.connected < 0))[:, None]
        light = samples[:, :LIGHT_END].reshape(self.count, RAYS, LIGHT_CHANNELS)
        light[:, :, 1] += 0.54 * beam
        light[:, :, 4] += 0.85 * beam
        np.minimum(light, 1, out=light)
        return samples


@torch.inference_mode()
def assess(actor: Listener, count: int, seed: int, *, controls: bool = True,
           bench: type[ReferenceBench] = ReferenceBench, **world_args) -> dict:
    scenarios = {"normal": {}}
    if controls:
        scenarios.update({"muted": {"quiet": True}, "words_reversed": {"word_swap": True},
                          "lamp_reversed": {"light_swap": True},
                          "both_reversed": {"light_swap": True, "word_swap": True},
                          "new_request": {"new_request": True}, "wider_bench": {"farther": True}})
    device = actor.motor.weight.device
    outcome = {}
    for name, changes in scenarios.items():
        world = bench(count, seed, **{**world_args, **changes})
        samples = world.observe()
        earlier = torch.full((count, 5), -1, dtype=torch.long, device=device)
        memory = actor.start(count)
        consumed = np.zeros(count, np.bool_)
        selected = np.full(count, -1, dtype=np.int64)
        repaired = np.zeros(count, np.bool_)
        original_fault = world.fault_site.copy()
        original_light = (world.pointed ^ int(world.light_swap)).copy()
        original_condition = world.fault.copy()
        while not consumed.all():
            drive, _, _, memory = actor(torch.as_tensor(samples, device=device)[None], earlier[None], memory)
            earlier = muscle_drives(drive[0].argmax(-1))
            samples, _, audit = world.step(earlier.cpu().numpy())
            newly_done = audit["done"] & ~consumed
            selected[newly_done] = world.connected[newly_done]
            repaired[newly_done] = audit["finished"][newly_done]
            consumed |= newly_done
        correct = selected == original_fault
        aimed = original_light == original_fault
        outcome[name] = {"jobs": count, "correct_grips": int(correct.sum()), "repairs": int(repaired.sum()),
                         "grips_on_lit_canister": int((selected == original_light).sum()),
                         "no_grip": int((selected < 0).sum()),
                         "fault_at_lamp": int(aimed.sum()), "correct_when_fault_at_lamp": int((correct & aimed).sum()),
                         "correct_when_fault_away_from_lamp": int((correct & ~aimed).sum()),
                         "repairs_by_condition": {fault: int((repaired & (original_condition == i)).sum())
                                                  for i, fault in enumerate(CONDITIONS)}}
    return outcome


def load_reference(path: Path, device: torch.device) -> tuple[Listener, dict]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "hearth-reference-v1":
        raise ValueError("Expected a reference bench checkpoint")
    actor = Listener().to(device)
    actor.load_state_dict(data["weights"])
    return actor.eval(), data


def train(args: argparse.Namespace, device: torch.device) -> None:
    learner = Training(args.worlds, args.seed, 0, device)
    if args.resume:
        learner.agent, _ = load_reference(args.resume, device)
    else:
        learner.agent = load_listener(args.listener, device)
    learner.agent.train()
    learner.optim = torch.optim.Adam(learner.agent.parameters(), lr=0.00042, eps=1e-5)
    learner.teacher.load_state_dict(learner.agent.perception.state_dict())
    learner.memory = learner.agent.start(args.worlds)
    learner.world = ReferenceBench(args.worlds, args.seed, simple_fault=args.warmup > 0)
    before = assess(learner.agent, 96, 13251)
    history = []
    args.out.mkdir(parents=True, exist_ok=True)
    while learner.frames < args.ticks:
        learner.world.simple_fault = learner.frames < args.warmup
        length = min(40, (args.ticks - learner.frames + args.worlds - 1) // args.worlds)
        batch, _ = learner.gather(length)
        learner.train_batch(batch)
        if learner.updates % 18 == 0 or learner.frames >= args.ticks:
            development = assess(learner.agent, 80, 186097, controls=False,
                                 simple_fault=learner.world.simple_fault)["normal"]
            history.append({"ticks": learner.frames, **development})
            print(f"{learner.frames:>9,} ticks  {development['correct_grips']}/80 correct grips, "
                  f"{development['repairs']} repairs", flush=True)
            torch.save({"format": "hearth-reference-v1", "weights": learner.agent.state_dict(),
                        "ticks": learner.frames}, args.out / "ember.pt")
    after = assess(learner.agent, args.evaluate_worlds, 847758)
    metrics = {"seed": args.seed, "training_ticks": learner.frames, "before": before,
               "development": history, "matched_opening_jobs": after}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listener", type=Path, default=Path("runs/english-listener/listener.pt"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/english-reference"))
    parser.add_argument("--ticks", type=int, default=3000000)
    parser.add_argument("--warmup", type=int, default=350000)
    parser.add_argument("--worlds", type=int, default=192)
    parser.add_argument("--evaluate-worlds", type=int, default=320)
    parser.add_argument("--seed", type=int, default=93035)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.ticks, args.worlds, args.evaluate_worlds) <= 0 or not 0 <= args.warmup < args.ticks:
        parser.error("Choose positive training counts and a shorter warmup")
    torch.set_num_threads(2)
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()

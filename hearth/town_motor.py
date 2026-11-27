"""Learn coordinated movement and grip through contact and relief in Hearth."""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .town import Item, MOVES, Streets, Town, VIEW
from .town_walking import Replay


PRESSURE = (0.0, 0.44, 1.0)
COMMANDS = len(MOVES) * len(PRESSURE)
VISUAL = VIEW * VIEW * 4
BODY = 7
MUSCLES = len(MOVES) + len(PRESSURE)
FEATURES = VISUAL + BODY + MUSCLES

BODY_CASES = {
    "nearby": "Food one step away",
    "farther": "Food farther away",
    "other_side": "Food on the other side",
    "comfortable": "Same view, comfortable body",
    "spool": "A spool in place of the food",
}


def arrange_case(world, case):
    """Arrange initial conditions for a comparison, then hand control to the learned body."""
    if case not in BODY_CASES:
        raise ValueError("Unknown body practice case")
    reserve = 92.0 if case == "comfortable" else 39.0
    world.reserve[:] = reserve
    world.sensation = (75.0 - reserve) / 52.0 if reserve < 75.0 else 0.0
    offset = {"farther": (3, 1), "other_side": (-1, 0)}.get(case, (1, 0))
    target = world.ember + np.asarray(offset, dtype=np.float32)
    edible = case != "spool"
    world.items = [Item("bread" if edible else "blue spool", target, edible=edible),
                   Item("violet spool", world.ember + np.array((0, -2), dtype=np.float32))]


def encode(sensed, effort):
    image = np.concatenate((sensed.light, (sensed.glow[..., None] * 255).astype(np.uint8)), axis=-1)
    body = sensed.body.copy()
    body[:2] = np.clip(body[:2], -0.5, 0.5) + 0.5
    command = np.zeros(MUSCLES, dtype=np.uint8)
    walking, grip = divmod(effort, len(PRESSURE))
    command[[walking, len(MOVES) + grip]] = 255
    return np.concatenate((image.reshape(-1), (body * 255).round().clip(0, 255).astype(np.uint8), command))


def drive(choice):
    walk, hold = divmod(int(choice), len(PRESSURE))
    return walk, PRESSURE[hold]


class MotorMind(nn.Module):
    """A shared representation for choosing muscle drives and anticipating their effects."""

    def __init__(self, width=128, *, spatial=False):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.eye = nn.Sequential(nn.Conv2d(4, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(), nn.Flatten(),
                                     nn.Linear(VIEW * VIEW * 24, 96), nn.LayerNorm(96), nn.SiLU())
        else:
            self.eye = nn.Sequential(nn.Linear(VISUAL, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(BODY + MUSCLES, 64), nn.LayerNorm(64), nn.SiLU())
        self.event = nn.Sequential(nn.Linear(160, width), nn.LayerNorm(width), nn.SiLU())
        self.value = nn.Linear(width, COMMANDS)
        self.effort = nn.Embedding(COMMANDS, 32)
        self.expect = nn.Sequential(nn.Linear(width + 32, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width))

    def represent(self, observations):
        signal = observations.float() / 255
        light = signal[:, :VISUAL]
        if self.spatial:
            light = light.reshape(-1, VIEW, VIEW, 4).permute(0, 3, 1, 2)
        return self.event(torch.cat((self.eye(light), self.body(signal[:, VISUAL:])), dim=-1))

    def forward(self, observations):
        return self.value(self.represent(observations))

    def expected(self, sense, commands):
        return self.expect(torch.cat((sense, self.effort(commands)), dim=-1))

    @torch.inference_mode()
    def choose(self, sensed, previous):
        device = self.value.weight.device
        return int(self(torch.from_numpy(encode(sensed, previous)[None]).to(device)).argmax())


def restore_motor(stored, device="cpu"):
    if stored.get("format") not in ("hearth-town-motor-v1", "hearth-town-motor-v2"):
        raise ValueError("Expected a body-trained town checkpoint")
    model = MotorMind(spatial=stored["format"] == "hearth-town-motor-v2").to(device)
    model.load_state_dict(stored["weights"])
    return model.eval()


class Encounters:
    """Run actual Town bodies in randomized, reachable situations."""

    def __init__(self, count, seed, *, challenge=False, varied=False, stock=False):
        self.random = np.random.default_rng(seed)
        streets = Streets()
        self.worlds = [Town(seed + i, streets=streets) for i in range(count)]
        self.challenge = challenge
        self.varied = varied
        self.stock = stock
        self.effort = np.zeros(count, dtype=np.int64)
        self.edible = np.zeros(count, dtype=bool)
        self.hungry = np.zeros(count, dtype=bool)
        self.reset(np.arange(count))

    def reset(self, ids):
        rng = self.random
        for i in ids:
            world = self.worlds[i]
            center = np.asarray(((15, 9), (23, 13), (24, 4), (6, 13))[rng.integers(4)], dtype=np.float32)
            world.position[:] = center + rng.uniform(-0.15, 0.15, 2)
            world.velocity[:] = 0
            world.clock = 0
            world.jaw = 0
            world.held = None
            world.bump = False
            world.taste = 0
            hungry = rng.random() < 0.76
            world.reserve[:] = rng.uniform(22, 52) if hungry else rng.uniform(88, 97)
            world.sensation = float(np.clip((75 - world.reserve[0]) / 52, 0, 1))
            self.hungry[i] = hungry
            self.effort[i] = 0
            food = ("bread", "red apple", "green apple") if self.stock else ("bread", "red apple")
            equipment = ("blue spool", "violet spool") if self.stock else ("blue spool",)
            edible = rng.random() < 0.87
            name = str(rng.choice(food if edible else equipment))
            if self.varied:
                limit = int(rng.choice((1, 2, 3, 4))) if self.challenge else int(rng.choice((0, 0, 1, 1, 2, 3)))
                options = world.streets.offsets.reshape(-1, 2)
                radius = np.abs(options).sum(-1)
                possible = world.streets.lens(world.position, np.array([[np.nan, np.nan]]))[0][0]
                lit = possible.reshape(-1, 3).any(-1)
                pool = center + options[(radius == limit) & lit]
                clear = pool[~world.streets.blocked(pool)]
                target = center if not len(clear) else clear[rng.integers(len(clear))]
            else:
                options = rng.permutation(len(MOVES) - 1) + 1
                offset = int(rng.choice((1, 2, 3))) if self.challenge else int(rng.choice((0, 0, 1, 1, 2)))
                spots = [center + MOVES[j] * offset for j in options if not world.streets.blocked(center + MOVES[j] * offset)]
                target = spots[0]
            world.items = [Item(name, target.copy(), edible=edible)]
            if self.varied and rng.random() < 0.5:
                scatter = center + world.streets.offsets.reshape(-1, 2)
                candidates = scatter[~world.streets.blocked(scatter) & ((scatter != target).any(-1)) &
                                     (np.abs(scatter - center).sum(-1) >= 1)]
                position = candidates[rng.integers(len(candidates))]
                world.items.append(Item(str(rng.choice(equipment)), position.copy()))
            self.edible[i] = edible
            world.lamp = None

    def view(self):
        return np.stack([encode(world.observe(), action) for world, action in zip(self.worlds, self.effort, strict=True)])

    def step(self, commands):
        payoff = np.empty(len(self.worlds), dtype=np.float32)
        tasted = np.zeros(len(self.worlds), dtype=bool)
        expired = np.zeros(len(self.worlds), dtype=bool)
        for i, (world, choice) in enumerate(zip(self.worlds, commands, strict=True)):
            walking, pressure = drive(choice)
            signal = world.sensation
            previous_taste = world.taste
            world.step(walking, pressure)
            tasted[i] = world.taste > previous_taste + 0.14
            payoff[i] = 1.6 * signal * tasted[i] + 3.4 * (signal - world.sensation) - 0.025 * world.bump
            payoff[i] -= 0.002 * pressure + 0.001 * np.linalg.norm(world.velocity[0])
            if self.stock:
                payoff[i] -= 0.006 * world.jaw + 0.004 * (world.held is not None)
            expired[i] = world.clock >= 42
        self.effort[:] = commands
        return payoff, expired, tasted


@torch.inference_mode()
def assess(model, device, seed, challenge, *, varied=False, stock=False):
    practice = Encounters(96, seed, challenge=challenge, varied=varied, stock=stock)
    started = np.stack([world.ember.copy() for world in practice.worlds])
    tasted = np.zeros(len(practice.worlds), dtype=bool)
    for _ in range(42):
        sensed = torch.from_numpy(practice.view()).to(device)
        actions = model(sensed).argmax(-1).cpu().numpy()
        _, _, outcome = practice.step(actions)
        tasted |= outcome
    states = {"uncomfortable_with_food": practice.hungry & practice.edible,
              "comfortable_with_food": ~practice.hungry & practice.edible}
    report = {key: {"ate": int((subset & tasted).sum()), "trials": int(subset.sum())} for key, subset in states.items()}
    displacement = np.linalg.norm(np.stack([world.ember for world in practice.worlds]) - started, axis=-1)
    report["walked"] = int((displacement > 0.5).sum())
    return report


class Consequences:
    """Remember several consecutive effects, including scarce contact and relief."""

    horizon = 4
    discount = 0.96 ** horizon

    def __init__(self):
        self.usual = Replay(100_000, FEATURES)
        self.relief = Replay(20_000, FEATURES)
        self.history = deque()

    def add(self, seen, action, reward, after, done):
        self.history.append((seen, action, reward, after, done))
        if len(self.history) < self.horizon:
            return
        initial, commanded, _, _, _ = self.history[0]
        total = np.zeros_like(reward)
        terminal = np.zeros_like(done)
        outcome = self.history[-1][3].copy()
        for step, (_, _, felt, reached, stop) in enumerate(self.history):
            total += (0.96 ** step) * felt * ~terminal
            ending = stop & ~terminal
            outcome[ending] = reached[ending]
            terminal |= stop
        self.usual.add(initial, commanded, total, outcome, terminal)
        bright = total > 0.03
        if bright.any():
            self.relief.add(initial[bright], commanded[bright], total[bright], outcome[bright], terminal[bright])
        self.history.popleft()

    def sample(self, rng, device):
        if self.relief.filled < 48:
            return self.usual.sample(rng, device)
        ordinary = self.usual.sample(rng, device, count=128)
        recovered = self.relief.sample(rng, device, count=32)
        return tuple(torch.cat((left, right)) for left, right in zip(ordinary, recovered, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=426133)
    parser.add_argument("--spatial", action="store_true", help="Train with local visual features and varied encounters")
    parser.add_argument("--stock", action="store_true", help="Practice with the town's variety of food and spools")
    parser.add_argument("--start", type=Path, help="Continue from a compatible body-trained checkpoint")
    args = parser.parse_args()
    if min(args.updates, args.worlds) < 1:
        parser.error("Training needs positive numbers of steps and worlds")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 7)
    device = torch.device(args.device)
    if args.start:
        saved = torch.load(args.start, map_location="cpu", weights_only=True)
        model = restore_motor(saved, device).train()
        if model.spatial != args.spatial:
            parser.error("Use the same visual architecture as the starting checkpoint")
    else:
        model = MotorMind(spatial=args.spatial).to(device)
    target = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00052)
    practice = Encounters(args.worlds, args.seed, varied=args.spatial, stock=args.stock)
    replay = Consequences()
    random_move = np.zeros(args.worlds, dtype=np.int64)
    random_grip = np.zeros_like(random_move)
    left = np.zeros_like(random_move)
    args.out.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    best = -np.inf
    for step in range(1, args.updates + 1):
        seen = practice.view()
        with torch.no_grad():
            actions = model(torch.from_numpy(seen).to(device)).argmax(-1).cpu().numpy()
        replaying = left > 0
        start = (rng.random(args.worlds) < max(0.025, 0.44 - step / 3000)) & ~replaying
        random_move[start] = rng.integers(0, len(MOVES), size=start.sum())
        random_grip[start] = rng.integers(0, len(PRESSURE), size=start.sum())
        left[start] = rng.integers(3, 10, size=start.sum())
        exploring = replaying | start
        actions[exploring] = random_move[exploring] * len(PRESSURE) + random_grip[exploring]
        left[exploring] -= 1
        reward, done, _ = practice.step(actions)
        replay.add(seen, actions, reward, practice.view(), done)
        practice.reset(np.flatnonzero(done))
        left[done] = 0
        if not replay.usual.filled:
            continue
        before, action, felt, after, finished = replay.sample(rng, device)
        latent = model.represent(before)
        got = model.value(latent).gather(1, action[:, None]).squeeze(1)
        with torch.no_grad():
            next_action = model(after).argmax(-1, keepdim=True)
            after_latent = target.represent(after)
            expected = felt + replay.discount * ~finished * target.value(after_latent).gather(1, next_action).squeeze(1)
        forecast = model.expected(latent, action)
        # The target is what this body actually sensed next. Negative examples come from other experiences.
        contrasts = F.normalize(forecast) @ F.normalize(after_latent).T / 0.12
        event_loss = F.cross_entropy(contrasts, torch.arange(len(action), device=device))
        loss = F.smooth_l1_loss(got, expected) + 0.025 * event_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 80 == 0:
            target.load_state_dict(model.state_dict())
        if step % 300 == 0 or step == args.updates:
            own = assess(model, device, args.seed + 975, False, varied=args.spatial, stock=args.stock)
            farther = assess(model, device, args.seed + 2051, True, varied=args.spatial, stock=args.stock)
            scores = {"updates": step, "practiced_distance": own, "new_distance": farther}
            print(json.dumps(scores), f"{monotonic()-started:.1f}s", flush=True)
            score = own["uncomfortable_with_food"]["ate"] + farther["uncomfortable_with_food"]["ate"]
            score -= 0.65 * (own["comfortable_with_food"]["ate"] + farther["comfortable_with_food"]["ate"])
            if score > best:
                best = score
                temporary = args.out / "motor.tmp"
                torch.save({"format": "hearth-town-motor-v2" if args.spatial else "hearth-town-motor-v1",
                            "weights": model.state_dict(), "updates": step, "frames": step * args.worlds}, temporary)
                temporary.replace(args.out / "motor.pt")
                (args.out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()

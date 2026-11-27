"""Learn locomotion from the visible light and physical consequences of movement."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .town import HALF_VIEW, MOVES, VIEW, Senses, Streets, move


VISUAL = VIEW * VIEW * 4
FEATURES = VISUAL + 2


def encoded(light, glow, velocity):
    image = np.concatenate((light, (glow[..., None] * 255).astype(np.uint8)), axis=-1)
    motion = ((velocity.clip(-0.5, 0.5) + 0.5) * 255).astype(np.uint8)
    return np.concatenate((image.reshape(-1, VISUAL), motion), axis=-1)


class Walker(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(VISUAL, 144), nn.LayerNorm(144), nn.SiLU(), nn.Linear(144, 80), nn.SiLU())
        self.choose = nn.Sequential(nn.Linear(82, 80), nn.SiLU(), nn.Linear(80, len(MOVES)))

    def forward(self, view):
        features = view.float() / 255
        eye = self.visual(features[..., :VISUAL])
        return self.choose(torch.cat((eye, 2 * features[..., VISUAL:] - 1), dim=-1))

    @torch.inference_mode()
    def scores(self, sensed: Senses):
        normal = encoded(sensed.light[None], sensed.glow[None], sensed.body[None, :2])
        return self(torch.from_numpy(normal).to(self.choose[-1].weight.device))[0]

    def act(self, sensed: Senses) -> int:
        return int(self.scores(sensed).argmax())


class Practice:
    """Parallel visits to lanterns on real town terrain."""

    def __init__(self, count, seed, *, unlit=0.16):
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.streets = Streets()
        self.unlit = unlit
        self.position = np.zeros((count, 2), dtype=np.float32)
        self.velocity = np.zeros_like(self.position)
        self.lamp = np.zeros_like(self.position)
        self.reserve = np.zeros(count, dtype=np.float32)
        self.age = np.zeros(count, dtype=np.int32)
        yy, xx = np.nonzero(~self.streets.solid)
        self.cells = np.stack((xx, yy), axis=1)
        self.pairs = []
        for x, y in self.cells:
            own = np.array((x, y))
            outlook = self.streets.visible[y, x]
            nearby = self.streets.offsets[outlook]
            choices = own + nearby
            spacing = (nearby * nearby).sum(-1)
            self.pairs.append(choices[(spacing >= 4) & (spacing <= 16) & ~self.streets.blocked(choices)])
        self.cells = self.cells[[len(group) > 0 for group in self.pairs]]
        self.pairs = [group for group in self.pairs if len(group)]
        self.from_center = np.linalg.norm(self.streets.offsets, axis=-1)
        self.reset(np.ones(count, dtype=bool))

    def reset(self, selected):
        rows = np.flatnonzero(selected)
        origins = self.rng.integers(0, len(self.cells), len(rows))
        if not len(rows):
            return
        self.position[rows] = self.cells[origins] + self.rng.uniform(-0.29, 0.29, (len(rows), 2))
        self.lamp[rows] = np.stack([self.pairs[i][self.rng.integers(len(self.pairs[i]))] for i in origins])
        self.lamp[rows[self.rng.random(len(rows)) < self.unlit]] = np.nan
        self.velocity[rows] = 0
        self.reserve[rows] = self.rng.uniform(10, 100, len(rows))
        self.age[rows] = 0
        self.light, self.glow = self.streets.lens(self.position, self.lamp)

    def view(self):
        return encoded(self.light, self.glow, self.velocity)

    def step(self, actions):
        old = self.glow
        contact = move(self.streets, self.position, self.velocity, actions, self.reserve)
        self.age += 1
        self.light, self.glow = self.streets.lens(self.position, self.lamp)
        known = old.max((1, 2)) > 0
        present = self.glow.max((1, 2)) > 0
        prior = (old * self.from_center).sum((1, 2)) / old.sum((1, 2)).clip(min=0.001)
        next_ = (self.glow * self.from_center).sum((1, 2)) / self.glow.sum((1, 2)).clip(min=0.001)
        closeness = np.where(known, prior, 4.7) - np.where(present, next_, 4.7)
        in_light = self.glow[:, HALF_VIEW, HALF_VIEW] >= 0.98
        moving = actions != 0
        arrived = in_light & (old[:, HALF_VIEW, HALF_VIEW] < 0.98)
        still = np.linalg.norm(self.velocity, axis=-1) < 0.10
        reward = (0.24 * closeness + 0.65 * arrived + 0.19 * (in_light & still) - 0.025 - 0.14 * contact
                  - moving * np.where(in_light, 0.060, np.where(known, 0.008, 0.090)))
        ended = self.age >= 38
        return reward.astype(np.float32), ended, in_light


@torch.inference_mode()
def assess(model, device, seed, unlit=0):
    practice = Practice(192, seed, unlit=unlit)
    reached = np.zeros(practice.count, dtype=bool)
    steady = np.zeros(practice.count, dtype=int)
    physical = practice.position.copy()
    for _ in range(38):
        actions = model(torch.from_numpy(practice.view()).to(device)).argmax(1).cpu().numpy()
        _, _, arrived = practice.step(actions)
        reached |= arrived
        steady = np.where(arrived, steady + 1, 0)
    return {"trials": practice.count, "reached": int(reached.sum()), "stayed": int((steady >= 10).sum()),
            "walked": int((np.linalg.norm(practice.position - physical, axis=-1) > 0.5).sum())}


class Replay:
    def __init__(self, size, features=FEATURES):
        self.size = size
        self.current = 0
        self.filled = 0
        self.observed = np.empty((size, features), dtype=np.uint8)
        self.next = np.empty_like(self.observed)
        self.commands = np.empty(size, dtype=np.int64)
        self.rewards = np.empty(size, dtype=np.float32)
        self.done = np.empty(size, dtype=np.bool_)

    def add(self, seen, command, reward, last, done):
        n = len(seen)
        rows = (self.current + np.arange(n)) % self.size
        for slot, source in ((self.observed, seen), (self.next, last), (self.commands, command),
                             (self.rewards, reward), (self.done, done)):
            slot[rows] = source
        self.current = (self.current + n) % self.size
        self.filled = min(self.filled + n, self.size)

    def sample(self, rng, device, count=160):
        rows = rng.integers(0, self.filled, size=count)
        return tuple(torch.from_numpy(field[rows]).to(device) for field in
                     (self.observed, self.commands, self.rewards, self.next, self.done))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=192)
    parser.add_argument("--updates", type=int, default=4900)
    parser.add_argument("--seed", type=int, default=45186211)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 1 <= args.worlds <= 1024 or args.updates < 1:
        parser.error("Choose positive training counts and up to 1024 practices in parallel")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 72)
    device = torch.device(args.device)
    model = Walker().to(device)
    targets = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00042)
    practice = Practice(args.worlds, args.seed)
    replay = Replay(50_000)
    best = -1
    first = monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.updates + 1):
        view = practice.view()
        with torch.no_grad():
            act = model(torch.from_numpy(view).to(device)).argmax(1).cpu().numpy()
        chance = max(0.045, 0.84 - step / 3000)
        explore = rng.random(practice.count) < chance
        act[explore] = rng.integers(0, len(MOVES), size=explore.sum())
        reward, done, _ = practice.step(act)
        replay.add(view, act, reward, practice.view(), done)
        if done.any():
            practice.reset(done)
        seen, action, felt, after, finished = replay.sample(rng, device)
        with torch.no_grad():
            choices = model(after).argmax(1, keepdim=True)
            expected = felt + 0.96 * ~finished * targets(after).gather(1, choices).squeeze(1)
        got = model(seen).gather(1, action[:, None]).squeeze(1)
        difference = F.smooth_l1_loss(got, expected)
        optimizer.zero_grad(set_to_none=True)
        difference.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 75 == 0:
            targets.load_state_dict(model.state_dict())
        if step == 1 or step % 400 == 0 or step == args.updates:
            score = assess(model, device, args.seed + 7264)
            quiet = assess(model, device, args.seed + 1332, unlit=1)
            print(step, score, quiet, f"{monotonic() - first:.1f}s", flush=True)
            quality = score["reached"] + score["stayed"] - 0.30 * quiet["walked"]
            if quality > best:
                best = quality
                torch.save({"format": "hearth-town-walker-v1", "weights": model.state_dict(), "moves": step * args.worlds},
                           args.out / "walker.pt")
    stored = torch.load(args.out / "walker.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(stored["weights"])
    result = {"visible": assess(model, device, args.seed + 291836),
              "no_lamp": assess(model, device, args.seed + 361477, unlit=1)}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()

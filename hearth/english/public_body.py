"""Learn carrying from light, grip and the sound of a spool landing."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, HEARING_END, LIGHT_END, RAYS
from .delivery_body import CarryBody, QuietDelivery, practice_body
from .name_world import lamp_reflections


class LampPractice(QuietDelivery):
    """Mara's lamp stays over a spool and then over the tray where she needs it."""

    def __init__(self, count, seed):
        self.practice = np.random.default_rng(seed + 74651)
        self.marked_place = np.full((count, 2), np.nan, dtype=np.float32)
        self.pause = np.zeros(count, dtype=bool)
        self.delay = np.zeros(count, dtype=np.int64)
        self.lamp_after = np.zeros(count, dtype=np.int64)
        self.glow_error = np.zeros((count, 2), dtype=np.float32)
        super().__init__(count, seed, quiet=True, after_drop=0, decision_model=None, caregiver=None)
        self.last_view = self.observe()

    def _next_jobs(self, mask):
        super()._next_jobs(mask)
        if not self.resting_bench:
            return
        rows = np.flatnonzero(mask)
        if not len(rows):
            return
        self.pause[mask] = self.practice.random(len(rows)) < 0.13
        self.delay[mask] = self.practice.choice((0, 0, 0, 0, 0, 7, 12), size=len(rows))
        self.lamp_after[mask] = np.where(self.delay[mask] > 0, self.clock + 1000, self.clock)
        self.deadline[mask] = np.where(self.pause[mask], 28, 91)
        spool = self.centers[rows, self.fault_site[rows]]
        tray = self.trays[rows, self.wanted_tray[rows]]
        self.glow_error[mask] = self.practice.uniform(-0.07, 0.07, (len(rows), 2))
        self.marked_place[mask] = np.stack((spool, tray), axis=1) + self.glow_error[mask]
        nearby = self.practice.random(len(rows)) < 0.50
        opening = np.where(nearby, spool, 0) + self.practice.uniform(-0.65, 0.65, len(rows))
        self.feet[mask] += (opening - self.body_position[mask])[:, None]

    def _partner_speech(self):
        # Grip, lamp and bench sounds remain available during silent motor practice.
        return None

    def observe(self):
        picture = self.physical_view()
        lamp = self.marked_place.copy()
        lamp[self.pause] = np.nan
        lamp[self.clock < self.lamp_after, 1] = np.nan
        reflection = lamp_reflections(self, lamp, picture)
        return np.concatenate((picture, reflection.reshape(self.count, 2 * RAYS)), axis=1)

    def step(self, drives):
        before = self.last_view
        quiet = self.pause.copy()
        old = before[:, LIGHT_END + 5] > 0.45
        samples, reward, audit = super().step(drives)
        carrying = samples[:, LIGHT_END + 5] > 0.45
        just_gripped = carrying & ~old & ~quiet
        reveal = just_gripped & (self.clock < self.lamp_after)
        self.lamp_after[reveal] = self.clock + self.delay[reveal]

        def distance(picture):
            perceived = picture[:, FRAME_SIZE:].reshape(self.count, 2, RAYS)
            center = (perceived * self.offsets).sum(-1)
            return np.where(perceived.any(-1), abs(center), 3.4)

        travel = distance(before)
        now = distance(samples)
        row = np.arange(self.count)
        target = old.astype(int)
        aimed = travel[row, target]
        closer = np.clip(aimed - now[row, target], -0.3, 0.3)
        waiting = old & (travel[:, 1] > 3.1)
        release = old & ~carrying
        clink = samples[:, HEARING_END] > 0.9
        ordinary = ~(quiet | audit["done"] & ~clink)
        aligned_grip = np.exp(-4 * travel[:, 0])
        aligned_tray = np.exp(-4 * now[:, 1])
        reward += ordinary * (1.4 * closer - 0.025 * np.minimum(aimed, 1.6))
        reward += just_gripped * (1.35 * aligned_grip - 0.60)
        reward += carrying * ordinary * (0.045 - 0.11 * (now[:, 0] > 2.5) * ~waiting)
        reward += clink * (2.7 * aligned_tray - 1.8)
        reward -= release * ordinary * ~clink * 0.21
        reward -= (quiet | waiting) * (0.24 * abs(samples[:, LIGHT_END + 3]) + 0.13 * samples[:, LIGHT_END + 4] * quiet)
        self.last_view = samples
        return samples, reward, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8832594)
    parser.add_argument("--worlds", type=int, default=288)
    parser.add_argument("--ticks", type=int, default=5_000_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.worlds, args.ticks) < 1:
        parser.error("Choose positive counts for worlds and steps")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    training = Training(args.worlds, args.seed, 0, device)
    training.world = LampPractice(args.worlds, args.seed + 35)
    training.agent = CarryBody().to(device)
    training.teacher = deepcopy(training.agent.perception).requires_grad_(False)
    training.optim = torch.optim.Adam(training.agent.parameters(), lr=0.00064, eps=1e-5)
    training.memory = training.agent.start(args.worlds)
    practice_body(training, args, device)


if __name__ == "__main__":
    main()

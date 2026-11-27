"""Continuing reinforcement learning and self-supervised event prediction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .model import Ember, muscle_drives
from .world import FRAME_SIZE, Conditions, Workshop


@dataclass
class Sequence:
    senses: Tensor
    previous: Tensor
    memory: tuple[Tensor, Tensor]
    drives: Tensor
    choices: Tensor
    logp: Tensor
    values: Tensor
    advantage: Tensor


class Training:
    def __init__(self, worlds: int, seed: int, language: int, device: torch.device) -> None:
        torch.manual_seed(seed)
        self.agent = Ember().to(device)
        self.teacher = deepcopy(self.agent.perception).requires_grad_(False)
        self.optim = torch.optim.Adam(self.agent.parameters(), lr=0.00065, eps=1e-5)
        self.rng = torch.Generator(device=device).manual_seed(seed + 572)
        self.world = Workshop(worlds, seed, language)
        self.device = device
        self.previous = torch.full((worlds, 5), -1, device=device, dtype=torch.long)
        self.memory = self.agent.start(worlds)
        self.frames = 0
        self.updates = 0
        self.schedule = "development"
        self.phase = ""

    def set_challenge(self, skip_warmup: bool = False) -> None:
        if self.schedule in ("adapt", "partial", "novel"):
            return
        if self.frames < 490_000 and not skip_warmup:
            label = "short shared repairs"
            conditions = Conditions(access="shared", spacing=0.46, timeout=64, held_pair=True)
        elif self.frames < 1_650_000 and not skip_warmup:
            label = "split access"
            conditions = Conditions(spacing=0.58, timeout=62, held_pair=True)
        else:
            label = "working bench"
            conditions = Conditions(spacing=0.83, timeout=56, held_pair=True)
        if label != self.phase:
            self.world.configure(conditions, opening=self.frames == 0)
            self.phase = label

    def sense(self, samples: np.ndarray) -> Tensor:
        return torch.as_tensor(samples, device=self.device)

    def advance(self, drives: Tensor) -> tuple[np.ndarray, np.ndarray, dict]:
        return self.world.step(drives.cpu().numpy())

    @torch.no_grad()
    def gather(self, steps: int) -> tuple[Sequence, dict]:
        senses = self.sense(self.world.observe())
        log = {key: [] for key in ("done", "finished", "access", "report", "grip", "repair", "age", "walk",
                                  "fault", "jaw")}
        start_memory = self.memory
        frames, motors, issued, sampled, logits_old, values, rewards = [], [], [], [], [], [], []
        for _ in range(steps):
            scores, value, _, self.memory = self.agent(senses[None], self.previous[None], self.memory)
            logp = scores[0].log_softmax(-1)
            noise = torch.rand(logp.shape, device=self.device, generator=self.rng).clamp_(1e-6, 1 - 1e-6)
            choices = (logp - (-noise.log()).log()).argmax(-1)
            drives = muscle_drives(choices)
            frames.append(senses)
            motors.append(self.previous)
            issued.append(drives)
            sampled.append(choices)
            logits_old.append(logp.gather(-1, choices[..., None]).squeeze(-1).sum(-1))
            values.append(value[0])
            samples, reward, audit = self.advance(drives)
            for key, history in log.items():
                history.append(audit[key][audit["done"]])
            self.previous = drives
            senses = self.sense(samples)
            rewards.append(reward)
        _, tail_value, _, _ = self.agent(senses[None], self.previous[None], self.memory)
        value = torch.stack([*values, tail_value[0]])
        delta = self.sense(np.asarray(rewards)) + 0.985 * value[1:] - value[:-1]
        advantage = torch.empty_like(delta)
        last = torch.zeros_like(value[0])
        for time in reversed(range(steps)):
            last = delta[time] + (0.985 * 0.961) * last
            advantage[time] = last
        self.frames += steps * self.world.count
        sequence = Sequence(
            torch.stack(frames), torch.stack(motors), start_memory, torch.stack(issued), torch.stack(sampled),
            torch.stack(logits_old), advantage + value[:-1],
            (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6),
        )
        return sequence, {key: np.concatenate(history) for key, history in log.items()}

    def train_batch(self, sequence: Sequence) -> float:
        count = self.world.count
        entropy_weight = 0.019 if self.frames < 1_800_000 else 0.009
        with torch.no_grad():
            teacher = self.teacher(sequence.senses[..., :FRAME_SIZE])
        for _ in range(3):
            order = torch.randperm(count, device=self.device, generator=self.rng)
            for batch in order.split(128):
                frames = sequence.senses[:, batch]
                previous = sequence.previous[:, batch]
                actions = sequence.drives[:, batch]
                memory = tuple(state[:, batch] for state in sequence.memory)
                scores, value, event, _ = self.agent(frames, previous, memory)
                logp = scores.log_softmax(-1)
                chosen = logp.gather(-1, sequence.choices[:, batch, :, None]).squeeze(-1).sum(-1)
                ratio = (chosen - sequence.logp[:, batch]).exp()
                advantage = sequence.advantage[:, batch]
                policy = -torch.minimum(ratio * advantage, ratio.clamp(0.82, 1.18) * advantage).mean()
                critic = F.mse_loss(value, sequence.values[:, batch])
                uncertainty = -(logp.exp() * logp).sum((-1, -2)).mean()
                forecast = self.agent.expected_events(event, actions)
                encoded = teacher[:, batch]
                loss = self._event_loss(forecast, encoded)
                total = policy + 0.50 * critic + 0.10 * loss - entropy_weight * uncertainty
                self.optim.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 0.65)
                self.optim.step()
        with torch.no_grad():
            for target, source in zip(self.teacher.parameters(), self.agent.perception.parameters(), strict=True):
                target.lerp_(source, 0.025)
            _, _, _, self.memory = self.agent(sequence.senses, sequence.previous, sequence.memory)
        self.updates += 1
        return float(loss.detach())

    @staticmethod
    def _event_loss(prediction: Tensor, embedding: Tensor) -> Tensor:
        losses = []
        for head, offsets in enumerate(((1, 2, 3), (5, 8, 11))):
            length = len(prediction) - offsets[-1]
            if length <= 0:
                continue
            target = sum(embedding[shift:shift + length] for shift in offsets) / len(offsets)
            forecast = F.normalize(prediction[:length, :, head], dim=-1)
            target = F.normalize(target, dim=-1)
            actual = 1 - (forecast * target).sum(-1)
            unrelated = 1 - (forecast * target.roll(1, dims=1 if target.size(1) > 1 else 0)).sum(-1)
            spread = F.relu(0.04 - forecast.flatten(0, 1).std(dim=0, unbiased=False)).mean()
            losses.append(actual.mean() + 0.6 * F.relu(0.19 + actual - unrelated).mean() + spread)
        return torch.stack(losses).mean() if losses else prediction.sum() * 0

    def snapshot(self) -> dict:
        world = self.world.snapshot()
        world["arrays"] = {name: torch.from_numpy(array) for name, array in world["arrays"].items()}
        return {
            "format": "ember-embodied-v3", "weights": self.agent.state_dict(), "target": self.teacher.state_dict(),
            "optimizer": self.optim.state_dict(), "workshop": world, "previous": self.previous,
            "memory": self.memory, "generator": self.rng.get_state(), "device": self.device.type,
            "frames": self.frames, "updates": self.updates, "phase": self.phase, "schedule": self.schedule,
        }

    @classmethod
    def restore(cls, data: dict, device: torch.device) -> Training:
        if data["format"] != "ember-embodied-v3" or data["device"] != device.type:
            raise ValueError("Restore an embodied checkpoint on the original device type")
        world = data["workshop"]
        trainer = cls(len(world["arrays"]["jaw"]), 0, world["language"], device)
        trainer.agent.load_state_dict(data["weights"])
        trainer.teacher.load_state_dict(data["target"])
        trainer.optim.load_state_dict(data["optimizer"])
        trainer.world = Workshop.restore(world)
        trainer.previous = data["previous"].to(device)
        trainer.memory = tuple(state.to(device) for state in data["memory"])
        trainer.rng.set_state(data["generator"].cpu())
        trainer.frames, trainer.updates = data["frames"], data["updates"]
        trainer.phase, trainer.schedule = data["phase"], data["schedule"]
        return trainer

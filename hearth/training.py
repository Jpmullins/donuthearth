"""Train the recurrent controller from its own actions and ensuing observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .learning import BODY_SAMPLES, Ember, batch_frames, experienced_value
from .workshop import Action, JobResult, Workshop


@dataclass
class Rollout:
    frames: Tensor
    memory: Tensor
    actions: Tensor
    log_prob: Tensor
    advantages: Tensor
    returns: Tensor
    next_senses: Tensor


class Training:
    def __init__(self, seed: int, count: int, device: torch.device) -> None:
        torch.manual_seed(seed)
        self.model = Ember().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0006)
        self.worlds = [Workshop(seed * 100_000 + index) for index in range(count)]
        self.last_actions = [-1] * count
        self.memory = self.model.initial_memory(count)
        self.rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.steps = 0
        self.updates = 0
        self.device = device

    @torch.no_grad()
    def collect(self, length: int) -> tuple[Rollout, list[JobResult]]:
        initial_memory = self.memory
        recent = batch_frames([world.observe() for world in self.worlds], self.last_actions, self.device)
        frames, issued, probabilities, values, rewards, outcomes = [], [], [], [], [], []
        jobs = []
        for _ in range(length):
            logits, value, _, self.memory = self.model(recent.unsqueeze(0), self.memory)
            log_probs = logits[0].log_softmax(-1)
            actions = torch.multinomial(log_probs.exp(), 1, generator=self.rng).squeeze(-1)
            self.last_actions = actions.tolist()
            observations = [
                world.step(Action(action)) for world, action in zip(self.worlds, self.last_actions, strict=True)
            ]
            frames.append(recent)
            issued.append(actions)
            probabilities.append(log_probs.gather(-1, actions[:, None]).squeeze(-1))
            values.append(value[0])
            rewards.append([experienced_value(observation) for observation in observations])
            recent = batch_frames(observations, self.last_actions, self.device)
            outcomes.append(recent[:, :BODY_SAMPLES])
            jobs.extend(world.last_result for world in self.worlds if world.last_result is not None)

        _, last_value, _, _ = self.model(recent.unsqueeze(0), self.memory)
        value = torch.stack([*values, last_value[0]])
        reward = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        # Every life continues across jobs and rollout boundaries.
        delta = reward + 0.97 * value[1:] - value[:-1]
        advantages = torch.empty_like(delta)
        tail = torch.zeros_like(value[0])
        for step in reversed(range(length)):
            tail = delta[step] + (0.97 * 0.94) * tail
            advantages[step] = tail
        self.steps += length * len(self.worlds)
        return Rollout(
            torch.stack(frames), initial_memory, torch.stack(issued), torch.stack(probabilities),
            (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6),
            advantages + value[:-1], torch.stack(outcomes),
        ), jobs

    def optimize(self, rollout: Rollout) -> float:
        count = len(self.worlds)
        entropy = 0.012 if self.steps < 1_000_000 else 0.007
        for _ in range(4):
            order = torch.randperm(count, device=self.device, generator=self.rng)
            for selection in order.split(32):
                logits, value, trace, _ = self.model(rollout.frames[:, selection], rollout.memory[:, selection])
                log_probs = logits.log_softmax(-1)
                choices = rollout.actions[:, selection]
                log_selected = log_probs.gather(-1, choices.unsqueeze(-1)).squeeze(-1)
                ratio = (log_selected - rollout.log_prob[:, selection]).exp()
                advantage = rollout.advantages[:, selection]
                policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
                value_loss = F.mse_loss(value, rollout.returns[:, selection])
                predicted = self.model.predict_senses(trace, choices)
                sensation_loss = F.mse_loss(predicted, rollout.next_senses[:, selection])
                uncertainty = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                loss = policy_loss + 0.5 * value_loss + 0.15 * sensation_loss - entropy * uncertainty
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
        with torch.no_grad():
            # Re-express the observed sequence using the updated recurrent weights.
            _, _, trace, self.memory = self.model(rollout.frames, rollout.memory)
            next_senses = self.model.predict_senses(trace, rollout.actions)
            error = F.mse_loss(next_senses, rollout.next_senses).item()
        self.updates += 1
        return error

    def snapshot(self) -> dict:
        return {
            "format": "ember-recurrent-v1",
            "weights": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "worlds": [world.snapshot() for world in self.worlds],
            "memory": self.memory,
            "last_actions": self.last_actions,
            "generator": self.rng.get_state(),
            "device_type": self.device.type,
            "steps": self.steps,
            "updates": self.updates,
        }

    @classmethod
    def restore(cls, data: dict, device: torch.device) -> Training:
        if data["device_type"] != device.type:
            raise ValueError("Resume on the original device type to preserve the sampling stream")
        trainer = cls(0, len(data["worlds"]), device)
        trainer.model.load_state_dict(data["weights"])
        trainer.optimizer.load_state_dict(data["optimizer"])
        trainer.worlds = [Workshop.restore(world) for world in data["worlds"]]
        trainer.last_actions = data["last_actions"]
        trainer.memory = data["memory"].to(device)
        trainer.rng.set_state(data["generator"].cpu())
        trainer.steps = data["steps"]
        trainer.updates = data["updates"]
        return trainer

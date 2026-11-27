"""Modality-specific perception, recurrent event memory, and independent muscles."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .world import ACTUATORS, BODY_END, FRAME_SIZE, LIGHT_END


MOTOR_GROUPS = (ACTUATORS[0] * ACTUATORS[1] * ACTUATORS[2], *ACTUATORS[3:])


def muscle_drives(choices: Tensor) -> Tensor:
    """Decode every simultaneous leg setting, with no gait or movement command."""
    legs, jaw, voice = choices.unbind(-1)
    return torch.stack((legs // 4, legs // 2 % 2, legs % 2, jaw, voice), dim=-1)


class Perception(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.light = nn.Sequential(nn.Linear(LIGHT_END, 48), nn.SiLU(), nn.Linear(48, 40))
        self.body = nn.Sequential(nn.Linear(BODY_END - LIGHT_END, 32), nn.SiLU(), nn.Linear(32, 24))
        self.audio = nn.Sequential(nn.Linear(FRAME_SIZE - BODY_END, 40), nn.SiLU(), nn.Linear(40, 32))
        self.combine = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 80))

    def forward(self, senses: Tensor) -> Tensor:
        light = self.light(senses[..., :LIGHT_END])
        body = self.body(senses[..., LIGHT_END:BODY_END])
        audio = self.audio(senses[..., BODY_END:])
        return self.combine(torch.cat((light, body, audio), dim=-1))


class Ember(nn.Module):
    """A fast sensorimotor trace and a slower, learned recurrent state."""

    def __init__(self, size: int = 112) -> None:
        super().__init__()
        self.size = size
        self.perception = Perception()
        self.fast = nn.GRU(80 + sum(ACTUATORS) + len(ACTUATORS), size)
        self.event = nn.GRU(size, size)
        # More initial persistence in the second GRU, with trainable timescales.
        with torch.no_grad():
            self.event.bias_ih_l0[size:2 * size].fill_(1.25)
        self.control = nn.Sequential(nn.Linear(2 * size + 80, size), nn.Tanh())
        self.motor = nn.Linear(size, sum(MOTOR_GROUPS))
        self.critic = nn.Linear(size, 1)
        self.expect = nn.Sequential(nn.Linear(size + sum(ACTUATORS), size), nn.SiLU(), nn.Linear(size, 160))
        self.register_buffer("motor_mask", torch.arange(max(MOTOR_GROUPS))[None, :] <
                             torch.tensor(MOTOR_GROUPS)[:, None], persistent=False)
        nn.init.orthogonal_(self.motor.weight, gain=0.012)
        nn.init.zeros_(self.motor.bias)

    def start(self, batch: int) -> tuple[Tensor, Tensor]:
        shape = (1, batch, self.size)
        return self.motor.weight.new_zeros(shape), self.motor.weight.new_zeros(shape)

    @staticmethod
    def command_bits(drives: Tensor, previous: bool = False) -> Tensor:
        offset = int(previous)
        return torch.cat([F.one_hot(drives[..., i] + offset, count + offset)
                          for i, count in enumerate(ACTUATORS)], dim=-1)

    def forward(self, frames: Tensor, previous: Tensor, memory: tuple[Tensor, Tensor],
                language: Tensor | None = None) -> tuple:
        perceived = self.perception(frames)
        if language is not None:
            perceived = perceived + language
        motor_trace = self.command_bits(previous, previous=True)
        fast, fast_state = self.fast(torch.cat((perceived, motor_trace), dim=-1), memory[0])
        event, event_state = self.event(fast, memory[1])
        active = self.control(torch.cat((perceived, fast, event), dim=-1))
        logits = self.motor(active)
        components = [F.pad(part, (0, max(MOTOR_GROUPS) - count))
                      for part, count in zip(logits.split(MOTOR_GROUPS, dim=-1), MOTOR_GROUPS, strict=True)]
        return torch.stack(components, dim=-2).masked_fill(~self.motor_mask, -1e9), \
            self.critic(active).squeeze(-1), event, (fast_state, event_state)

    def expected_events(self, event: Tensor, drives: Tensor) -> Tensor:
        motor = self.command_bits(drives).to(event.dtype)
        return self.expect(torch.cat((event, motor), dim=-1)).unflatten(-1, (2, 80))

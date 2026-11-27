"""A recurrent model of Ember's delivered sensory stream."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .workshop import CALL, Action, Observation, Speech


TEXT_BYTES = 32
BODY_SAMPLES = 16  # Ten light samples, pressure, sensation, four sound patterns.
SPEECH_START = BODY_SAMPLES + 2  # Presence and local bearing precede the bytes.
FRAME_SIZE = SPEECH_START + TEXT_BYTES + 1
MEMORY_SIZE = 64


def sensory_frame(observation: Observation, last_action: int) -> tuple[float, ...]:
    """Preserve sensor order and byte content. The final channel is Ember's own motor command."""
    speech = observation.speech
    payload = speech.payload if speech is not None else b""
    if len(payload) > TEXT_BYTES:
        raise ValueError("This workshop delivers at most 32 bytes per utterance")
    return (
        *(sample / 255.0 for sample in (*observation.surface, *observation.across)),
        observation.load / 4.0,
        observation.sensation / 3.0,
        *(float(observation.sound == pattern) for pattern in range(4)),
        float(speech is not None),
        float(speech.bearing if speech is not None else 0),
        *payload.ljust(TEXT_BYTES, b"\0"),
        float(last_action + 1),
    )


def batch_frames(observations: list[Observation], actions: list[int], device: torch.device) -> Tensor:
    return torch.tensor(
        [sensory_frame(observation, action) for observation, action in zip(observations, actions, strict=True)],
        dtype=torch.float32,
        device=device,
    )


class Ember(nn.Module):
    """Learn features, a persisting memory, actions, and sensory expectations together."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("byte_bits", 1 << torch.arange(8, dtype=torch.int32), persistent=False)
        width = SPEECH_START + TEXT_BYTES * 8 + len(Action) + 1
        self.encoder = nn.Sequential(nn.Linear(width, MEMORY_SIZE), nn.Tanh())
        self.memory = nn.GRU(MEMORY_SIZE, MEMORY_SIZE)
        self.actions = nn.Linear(MEMORY_SIZE, len(Action))
        self.value = nn.Linear(MEMORY_SIZE, 1)
        self.expectation = nn.Sequential(
            nn.Linear(MEMORY_SIZE + len(Action), MEMORY_SIZE),
            nn.Tanh(),
            nn.Linear(MEMORY_SIZE, BODY_SAMPLES),
        )
        nn.init.orthogonal_(self.actions.weight, gain=0.01)
        nn.init.zeros_(self.actions.bias)

    def initial_memory(self, worlds: int) -> Tensor:
        return self.actions.weight.new_zeros((1, worlds, MEMORY_SIZE))

    def forward(self, frames: Tensor, memory: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Binary representation preserves each byte, including its place in the utterance.
        raw_bytes = frames[..., SPEECH_START:-1].to(torch.int32)
        bits = raw_bytes.unsqueeze(-1).bitwise_and(self.byte_bits).ne(0).flatten(-2)
        previous = F.one_hot(frames[..., -1].long(), len(Action) + 1)
        samples = torch.cat((frames[..., :SPEECH_START], bits, previous), dim=-1)
        trace, memory = self.memory(self.encoder(samples), memory)
        return self.actions(trace), self.value(trace).squeeze(-1), trace, memory

    def predict_senses(self, trace: Tensor, actions: Tensor) -> Tensor:
        command = F.one_hot(actions, len(Action)).to(trace.dtype)
        return self.expectation(torch.cat((trace, command), dim=-1)).sigmoid()


def experienced_value(observation: Observation) -> float:
    """Training objective in terms of encountered sounds, sensation, and elapsed time."""
    if observation.sound == 2:
        consequence = 1.0
    elif observation.sound == 1:
        consequence = -1.0
    else:
        consequence = 0.0
    return consequence - 0.018 - 0.006 * observation.sensation


def ablate(observation: Observation, condition: str) -> Observation:
    if condition == "no_incoming_text":
        return replace(observation, speech=None)
    if condition == "no_touch":
        return replace(observation, load=0)
    if condition == "words_collapsed" and observation.speech is not None:
        return replace(observation, speech=Speech(CALL, observation.speech.bearing))
    return observation

"""Retain a seen detail across a break in conversation."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


class FollowUpMemory(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.listen = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(12), nn.Flatten(1), nn.Linear(12 * width, width), nn.LayerNorm(width), nn.GELU(),
        )
        self.readiness = nn.Linear(width, 2)
        self.compose_context = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(),
                                             nn.Linear(2 * width, width))

    def perceive(self, sound_groups: Tensor) -> tuple[Tensor, Tensor]:
        heard = self.listen(sound_groups.transpose(1, 2))
        return heard, self.readiness(heard)

    def retrieve(self, held: Tensor, heard: Tensor) -> tuple[Tensor, Tensor]:
        context = held + self.compose_context(torch.cat((held, heard), dim=-1))
        return context[:, None], context.new_zeros((len(context), 1), dtype=torch.bool)


@dataclass
class Referent:
    """An addressable sensory trace and the previous state of the response drive."""

    held: Tensor
    available: Tensor
    speaking_drive: Tensor

    @classmethod
    def start(cls, like: Tensor, width: int) -> "Referent":
        empty = like.new_zeros(len(like), dtype=torch.bool)
        return cls(like.new_zeros((len(like), width)), empty, empty.clone())

    def openings(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        store, recall = logits.sigmoid().unbind(-1)
        writing = store >= 0.76
        reading = (recall >= 0.76) & ~self.speaking_drive & (self.available | writing)
        self.speaking_drive = (recall >= 0.76) | (self.speaking_drive & (recall > 0.3))
        return writing, reading

    def keep(self, selected: Tensor, appearance: Tensor) -> None:
        self.held[selected] = appearance
        self.available |= selected

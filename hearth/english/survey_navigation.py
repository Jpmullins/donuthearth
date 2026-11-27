"""Learn an auditory direction and an oriented scan of visible objects."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, RAYS
from .hearing_stream import BANDS


class SurveyNavigation(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.direction = nn.Sequential(nn.Conv1d(BANDS, 64, 9, stride=3, padding=4), nn.GELU(),
                                       nn.Conv1d(64, 64, 13, padding=6), nn.GELU(),
                                       nn.Conv1d(64, 2, 5, padding=2))
        self.scan = nn.Sequential(nn.Conv1d(3 * LIGHT_CHANNELS + 1, 64, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(64, 64, 7, padding=3), nn.GELU(),
                                  nn.Conv1d(64, 1, 5, padding=2))
        self.glimpse = nn.Sequential(nn.Conv1d(3 * LIGHT_CHANNELS, width, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(width, width, 3, padding=1))
        self.activate = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def direction_logits(self, hearing: Tensor) -> Tensor:
        evidence = self.direction(hearing.transpose(1, 2))
        # Prefer a strongly heard sound even when silence occupies much of the buffer.
        clock = torch.linspace(-3, 0, evidence.size(-1), device=evidence.device, dtype=evidence.dtype)
        return torch.logsumexp(evidence + clock, dim=-1)

    def lights(self, physical: Tensor) -> Tensor:
        light = physical[..., :LIGHT_END].unflatten(-1, (RAYS, LIGHT_CHANNELS))
        return torch.cat((light[:, -1], light.mean(1), light.amax(1) - light.amin(1)), dim=-1).transpose(1, 2)

    def all_neighbors(self, lights: Tensor, anchor: Tensor) -> Tensor:
        features = torch.cat((lights, anchor[:, None, :]), dim=1)
        # The same scan is learned from both sides of the camera. Reversing the reading
        # order changes its physical direction without changing its learned weights.
        rightward = self.scan(features).squeeze(1)
        leftward = self.scan(features.flip(-1)).squeeze(1).flip(-1)
        return torch.stack((leftward, rightward), dim=1)

    def attended_view(self, physical: Tensor, hearing: Tensor, anchor: Tensor) -> tuple[Tensor, Tensor]:
        light = self.lights(physical)
        side = self.direction_logits(hearing).softmax(-1)
        neighbors = self.all_neighbors(light, anchor).softmax(-1)
        gaze = (side[..., None] * neighbors).sum(1)
        attended = (self.glimpse(light) * gaze[:, None]).sum(-1)
        return attended, gaze

    def focus(self, physical: Tensor, hearing: Tensor, memory: Tensor, mask: Tensor,
              anchor: Tensor) -> tuple[Tensor, Tensor]:
        attended, _ = self.attended_view(physical, hearing, anchor)
        requested = self.activate(memory[:, 0]).squeeze(-1) > 0
        one_view = F.pad(attended[:, None], (0, 0, 0, memory.size(1) - 1))
        hidden = torch.ones_like(mask)
        hidden[:, 0] = False
        return torch.where(requested[:, None, None], one_view, memory), torch.where(requested[:, None], hidden, mask)

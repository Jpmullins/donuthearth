"""Shared attention over sensory events, with a fresh byte-level language interface."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import ACTUATORS, FRAME_SIZE, LIGHT_CHANNELS, LIGHT_END, RAYS
from .ear import BANDS, TIME
from .experience_data import HISTORY
from .model import BEGIN, END, MAX_LENGTH, PAD


WIDTH = 96
SOUND_PATCHES = 8
SOUND_WIDTH = TIME // SOUND_PATCHES


class Experience(nn.Module):
    """Keep sensory events addressable while predicting and composing speech."""

    def __init__(self) -> None:
        super().__init__()
        self.vision = nn.Sequential(nn.Linear(LIGHT_END, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.view_change = nn.Linear(LIGHT_END, WIDTH, bias=False)
        self.local_light = nn.Sequential(nn.Linear(3 * LIGHT_CHANNELS, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.ray_order = nn.Parameter(torch.randn(RAYS, WIDTH) * 0.05)
        self.body = nn.Sequential(nn.Linear(FRAME_SIZE - LIGHT_END + len(ACTUATORS), WIDTH),
                                  nn.LayerNorm(WIDTH), nn.GELU())
        self.ear = nn.Sequential(nn.Conv1d(BANDS, WIDTH, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(WIDTH, WIDTH, 5, padding=2), nn.GELU(),
                                 nn.AvgPool1d(SOUND_WIDTH))
        self.sense = nn.Parameter(torch.randn(3, WIDTH) * 0.05)
        self.moment = nn.Parameter(torch.randn(HISTORY, WIDTH) * 0.05)
        self.acoustic_order = nn.Parameter(torch.randn(SOUND_PATCHES, WIDTH) * 0.05)
        self.summary = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.05)
        self.events = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            WIDTH, 4, 256, 0.08, batch_first=True, norm_first=True), 3,
            norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.next_sensory = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.next_light = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, LIGHT_END))

        self.bytes = nn.Embedding(PAD + 1, WIDTH, padding_idx=PAD)
        self.writing_order = nn.Parameter(torch.randn(MAX_LENGTH + 1, WIDTH) * 0.05)
        self.compose = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            WIDTH, 4, 256, 0.08, batch_first=True, norm_first=True), 2, norm=nn.LayerNorm(WIDTH))
        self.expression = nn.Linear(WIDTH, END + 1)

    def remember(self, frames: Tensor, sounds: Tensor, actions: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._combine(frames, self._hear(sounds), actions)

    def _combine(self, frames: Tensor, hearing: tuple[Tensor, Tensor],
                 actions: Tensor | None = None) -> tuple[Tensor, Tensor]:
        length = frames.size(1)
        if actions is None:
            actions = frames.new_zeros(*frames.shape[:2], len(ACTUATORS))
        camera = frames[..., :LIGHT_END]
        visual = self.vision(camera) + self.view_change(camera - camera[:, :1]) + self.sense[0] + self.moment[-length:]
        bodily = self.body(torch.cat((frames[..., LIGHT_END:], actions), dim=-1)) + self.sense[1] + self.moment[-length:]
        physical = torch.stack((visual, bodily), dim=2).flatten(1, 2)
        rays = camera.unflatten(-1, (RAYS, LIGHT_CHANNELS))
        detail = self.local_light(torch.cat((rays[:, 0], rays[:, -1], rays.amax(1) - rays.amin(1)), dim=-1))
        detail = detail + self.sense[0] + self.ray_order
        heard, silent = hearing
        present = torch.cat((self.summary.expand(len(frames), -1, -1), physical, detail, heard), dim=1)
        hidden = F.pad(silent, (1 + 2 * length + RAYS, 0), value=False)
        return self.events(present, src_key_padding_mask=hidden), hidden

    def _hear(self, sounds: Tensor) -> tuple[Tensor, Tensor]:
        air = sounds.reshape(-1, TIME, BANDS).transpose(1, 2)
        heard = self.ear(air).transpose(1, 2) + self.sense[2] + self.acoustic_order
        silent = sounds.eq(0).all(-1, keepdim=True).expand(-1, SOUND_PATCHES)
        return heard, silent

    def anticipate(self, memory: Tensor, frames: Tensor) -> tuple[Tensor, Tensor]:
        latest = frames[:, -1, :LIGHT_END]
        return latest + self.next_light(memory[:, 0]), self.next_sensory(memory[:, 0])

    def write_logits(self, memory: Tensor, hidden: Tensor, prefix: Tensor) -> Tensor:
        length = prefix.size(1)
        past = self.bytes(prefix) + self.writing_order[:length]
        future = torch.ones(length, length, dtype=torch.bool, device=prefix.device).triu(1)
        decoded = self.compose(past, memory, tgt_mask=future, memory_key_padding_mask=hidden)
        return self.expression(decoded)

    @torch.inference_mode()
    def write(self, memory: Tensor, hidden: Tensor, limit: int = MAX_LENGTH) -> list[bytes]:
        prefix = torch.full((len(memory), 1), BEGIN, dtype=torch.long, device=memory.device)
        ended = torch.zeros(len(memory), dtype=torch.bool, device=memory.device)
        for _ in range(limit + 1):
            byte = self.write_logits(memory, hidden, prefix)[:, -1].argmax(-1)
            byte = byte.masked_fill(ended, END)
            prefix = torch.cat((prefix, byte[:, None]), dim=1)
            ended |= byte.eq(END)
            if bool(ended.all()):
                break
        return [bytes(line[:line.index(END)] if END in line else line[:MAX_LENGTH])
                for line in prefix[:, 1:].tolist()]


def load_experience(path: Path, device: torch.device) -> tuple[Experience, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-experience-v2":
        raise ValueError("Expected an attention-based Ember checkpoint with local camera samples")
    model = Experience().to(device)
    model.load_state_dict(saved["weights"])
    return model.eval(), saved

"""Learn speech and turn-taking from Hearth's microphone samples."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch
from torch import nn

from .english.hearing_stream import BANDS, HISTORY_TICKS, SLICES


BLANK = 256
SILENCE = 0.045
QUIET_TICKS = 4
MAX_TICKS = HISTORY_TICKS


def readable(text: str) -> bytes:
    """Choose a spelling convention for audible training targets."""
    ascii_text = unicodedata.normalize("NFKD", text.replace("’", "'")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z' ]", " ", ascii_text.lower()).split()).encode()


class Utterance:
    """Collect a turn using only the microphone's changing signal."""

    def __init__(self):
        self.leading = deque(maxlen=2)
        self.chunks = []
        self.quiet = 0
        self.loud = 0
        self.wait_for_quiet = False

    def listen(self, recent: np.ndarray):
        chunk = recent[-SLICES:].copy()
        active = float(chunk.max()) >= SILENCE
        if self.wait_for_quiet:
            self.quiet = 0 if active else self.quiet + 1
            if self.quiet == QUIET_TICKS:
                self.wait_for_quiet = False
            return None
        if not self.chunks and not active:
            self.leading.append(chunk)
            return None
        if not self.chunks:
            self.chunks.extend(self.leading)
            self.leading.clear()
        self.chunks.append(chunk)
        self.quiet = 0 if active else self.quiet + 1
        self.loud += int(active)
        at_limit = len(self.chunks) >= MAX_TICKS
        if self.quiet < QUIET_TICKS and not at_limit:
            return None
        result = np.concatenate(self.chunks) if self.loud >= 3 else None
        self.chunks.clear()
        self.wait_for_quiet = at_limit and self.quiet < QUIET_TICKS
        self.quiet = 0
        self.loud = 0
        return result


class Temporal(nn.Module):
    def __init__(self, width, spacing):
        super().__init__()
        self.filter = nn.Conv1d(width, width, 5, dilation=spacing, padding=2 * spacing, groups=width)
        self.mix = nn.Conv1d(width, width, 1)
        self.norm = nn.LayerNorm(width)

    def forward(self, heard):
        change = self.mix(self.filter(heard.transpose(1, 2))).transpose(1, 2)
        return heard + torch.nn.functional.silu(self.norm(change))


@dataclass(frozen=True)
class Hearing:
    transcription: bytes
    invitation: float


class TownEar(nn.Module):
    def __init__(self, width=144):
        super().__init__()
        self.width = width
        self.input = nn.Sequential(nn.Linear(BANDS, width), nn.LayerNorm(width), nn.SiLU())
        self.filters = nn.ModuleList(Temporal(width, spacing) for spacing in (1, 2, 4, 8, 2, 1))
        self.context = nn.GRU(width, width // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.writing = nn.Linear(width, BLANK + 1)
        self.turn = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, signal: torch.Tensor, lengths: torch.Tensor):
        mask = torch.arange(signal.size(1), device=signal.device)[None] < lengths[:, None]
        x = self.input(torch.asinh(signal * 5)) * mask[..., None]
        for layer in self.filters:
            x = layer(x) * mask[..., None]
        x, _ = self.context(x)
        average = (x * mask[..., None]).sum(dim=1) / lengths[:, None]
        strongest = x.masked_fill(~mask[..., None], -torch.inf).amax(dim=1)
        return self.writing(x), self.turn(torch.cat((average, strongest), dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def hear(self, signal: np.ndarray) -> Hearing:
        device = self.writing.weight.device
        length = torch.tensor([len(signal)], device=device)
        letters, chance = self(torch.from_numpy(signal[None]).to(device), length)
        return Hearing(decode(letters[0].argmax(-1).tolist()), float(chance[0].sigmoid()))


def decode(choices) -> bytes:
    letters = bytearray()
    previous = BLANK
    for choice in choices:
        if choice != BLANK and choice != previous:
            letters.append(choice)
        previous = choice
    return bytes(letters)


def load_town_ear(path: Path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved.get("format") != "hearth-town-hearing-v1":
        raise ValueError("Expected a town hearing checkpoint")
    ear = TownEar(saved["width"])
    ear.load_state_dict(saved["weights"])
    return ear.to(device).eval()

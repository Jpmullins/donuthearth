"""Associate the view at a sound's onset with acoustic movements learned from hearing it."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .minecraft_mind import native_resolution
from .minecraft_voice import MOTOR_STEPS, STRIDE, Mouth, heard_bands


LOOKS = 3
RESERVED = 8
HISTORY = 256


@dataclass
class Encounter:
    view: np.ndarray
    sound: np.ndarray


class SceneVoice(nn.Module):
    """Map a sequence of visual features into a sequence of the mouth's learned motor features."""

    def __init__(self, width: int, mouth_width: int):
        super().__init__()
        self.mouth_width = mouth_width
        self.associate = nn.Sequential(nn.Flatten(), nn.LayerNorm(LOOKS * width),
                                       nn.Linear(LOOKS * width, 256), nn.GELU(),
                                       nn.Linear(256, (MOTOR_STEPS // STRIDE) * mouth_width), nn.Tanh())

    def forward(self, seen: Tensor) -> Tensor:
        return self.associate(seen).unflatten(-1, (MOTOR_STEPS // STRIDE, self.mouth_width))


class VocalGrounding:
    """Learn from Ember's causally paired retinal and acoustic recordings."""

    def __init__(self, directory: Path, eye: nn.Module, mouth: Mouth, width: int, device: torch.device):
        self.directory = directory / "scenes"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = directory / "grounding.pt"
        self.eye = eye
        self.mouth = mouth
        self.device = device
        self.model = SceneVoice(width, mouth.start.size(-1)).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, fused=device.type == "cuda")
        self.rng = np.random.default_rng(14)
        self.history: deque[Encounter] = deque(maxlen=HISTORY)
        self.opened: dict[Path, tuple[int, np.ndarray]] = {}
        self.count = 0
        self.steps = 0
        self.metrics = {}
        saved = sorted(self.directory.glob("*.npz"))
        self.count = len(saved)
        for path in saved[-HISTORY:]:
            with np.load(path, allow_pickle=False) as record:
                self.history.append(Encounter(native_resolution(record["view"]), record["sound"]))
        if self.checkpoint.is_file():
            checkpoint = torch.load(self.checkpoint, map_location=device, weights_only=True)
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.steps = checkpoint["steps"]
            self.metrics = checkpoint["metrics"]

    def observe(self, tick: int, view: np.ndarray, arrivals: list[Path], completed: list[Path]) -> None:
        for clip in arrivals:
            self.opened[clip] = tick, view.copy()
        for clip in completed:
            episode = self.opened.pop(clip, None)
            if episode is None:
                continue
            try:
                heard = heard_bands(clip)[:, -MOTOR_STEPS:]
            except (OSError, ValueError, wave.Error):
                continue
            onset, original_view = episode
            target = F.pad(heard, (0, MOTOR_STEPS - heard.size(-1))).numpy().astype(np.float16)
            name = self.directory / f"{onset:012d}-{clip.stem}.npz"
            if name.exists():
                continue
            stage = name.with_suffix(".tmp")
            with stage.open("wb") as stream:
                np.savez_compressed(stream, view=original_view, sound=target)
            stage.replace(name)
            self.history.append(Encounter(original_view, target))
            self.count += 1

    @torch.no_grad()
    def eyes(self, view: np.ndarray) -> Tensor:
        photos = torch.as_tensor(view, device=self.device).flatten(0, 1).float() / 255
        return self.eye(photos).unflatten(0, (len(view), LOOKS))

    @torch.no_grad()
    def batch(self, examples: list[Encounter]) -> tuple[Tensor, Tensor]:
        seen = self.eyes(np.stack([example.view for example in examples]))
        sound = torch.as_tensor(np.stack([example.sound for example in examples]),
                                device=self.device, dtype=torch.float32)
        return seen, self.mouth.encode(sound)

    def fit(self) -> None:
        if len(self.history) < 2 * RESERVED:
            return
        reserve = list(self.history)
        training, held = reserve[:-RESERVED], reserve[-RESERVED:]
        for _ in range(4):
            indices = self.rng.choice(len(training), size=min(16, len(training)), replace=False)
            seen, heard = self.batch([training[index] for index in indices])
            loss = F.smooth_l1_loss(self.model(seen), heard, beta=0.15)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
            self.optimizer.step()
            self.steps += 1
        self.metrics = self.evaluate(training[-32:], held)

    @torch.no_grad()
    def evaluate(self, training: list[Encounter], held: list[Encounter]) -> dict:
        seen, heard = self.batch(held)
        _, recordings = self.batch(training)
        expected = self.mouth.drive(heard)
        spoken = self.mouth.drive(self.model(seen))
        generic = self.mouth.drive(recordings.mean(0, keepdim=True))
        errors = ((spoken[:, None] - expected[None]).square() * (1 + expected[None])).mean((-1, -2))
        matched = errors.diag().mean().item()
        mask = torch.eye(len(held), dtype=torch.bool, device=self.device)
        shuffled = errors[~mask].mean().item()
        average = ((generic - expected).square() * (1 + expected)).mean().item()
        hits = int(errors.argmin(0).eq(torch.arange(len(held), device=self.device)).sum())
        return {"held": len(held), "matched": matched, "shuffled": shuffled, "average": average, "hits": hits,
                "helps": matched < 0.97 * min(shuffled, average) and hits >= 2}

    @torch.inference_mode()
    def speak(self, view: np.ndarray) -> Tensor | None:
        if self.metrics.get("helps"):
            return self.mouth.drive(self.model(self.eyes(view[None])))[0]
        return None

    def persist(self) -> None:
        stage = self.checkpoint.with_suffix(".tmp")
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "metrics": self.metrics}, stage)
        stage.replace(self.checkpoint)

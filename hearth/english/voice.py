"""An audio motor and a learned controller for its sound-producing movements."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import wave

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import MAX_LENGTH, PAD, encode


RATE = 16000
FFT = 512
HOP = 128
BANDS = FFT // 2 + 1
MOMENTS = 256


def pcm(samples: np.ndarray) -> bytes:
    target = BytesIO()
    with wave.open(target, "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return target.getvalue()


def analyze(wav: bytes) -> tuple[Tensor, int]:
    with wave.open(BytesIO(wav), "rb") as recording:
        if recording.getnchannels() != 1 or recording.getsampwidth() != 2:
            raise ValueError("The audio channel uses mono, 16-bit PCM")
        rate = recording.getframerate()
        raw = np.frombuffer(recording.readframes(rate * 8), dtype="<i2").astype(np.float32) / 32768
    if rate != RATE:
        # The short sinc kernel suppresses frequencies above the new sample rate.
        source = np.arange(0, len(raw) * RATE // rate) * (rate / RATE)
        neighbors = source.astype(np.int64)[:, None] + np.arange(-12, 13)
        offset = source[:, None] - neighbors
        cutoff = min(1, RATE / rate)
        kernels = cutoff * np.sinc(cutoff * offset) * np.maximum(0, 0.5 + 0.5 * np.cos(np.pi * offset / 13))
        raw = (raw[neighbors.clip(0, len(raw) - 1)] * kernels).sum(1).astype(np.float32)
    activity = np.flatnonzero(np.abs(raw) > 0.009)
    if not len(activity):
        raise ValueError("The caregiver's audio is silent")
    samples = torch.from_numpy(raw[max(0, activity[0] - 320):activity[-1] + 321].copy())
    duration = max(32, samples.numel() // HOP)
    spectrum = torch.stft(samples, FFT, HOP, window=torch.hann_window(FFT), return_complex=True)
    # Train on the sound that was heard. These bands carry neither phones nor text.
    bands = F.interpolate(spectrum.abs()[None], size=MOMENTS, mode="linear", align_corners=True)[0]
    return torch.log1p(bands * 4).T, duration


def sound(commands: Tensor, duration: int) -> np.ndarray:
    """Render band drives to pressure waves with an overlap-add oscillator bank."""
    duration = int(np.clip(duration, 24, 480))
    bands = F.interpolate(commands.detach().cpu().float().T[None], size=duration + 1,
                          mode="linear", align_corners=True)[0]
    levels = bands.clamp(0, 7).expm1() / 4
    window = torch.hann_window(FFT)
    rng = torch.Generator().manual_seed(32011)
    phase = torch.polar(torch.ones_like(levels), torch.rand(levels.shape, generator=rng) * (2 * torch.pi))
    previous = torch.zeros_like(phase)
    length = duration * HOP
    for _ in range(45):
        wave_out = torch.istft(levels * phase, FFT, HOP, window=window, length=length)
        rebuilt = torch.stft(wave_out, FFT, HOP, window=window, return_complex=True)
        direction = rebuilt - 0.95 * previous
        phase = direction / direction.abs().clamp_min(1e-8)
        previous = rebuilt
    rendered = torch.istft(levels * phase, FFT, HOP, window=window, length=length).numpy()
    return np.pad(rendered, (160, 1200))


class Voice(nn.Module):
    """Acquire movement in the audio organ from paired audible and visible expressions."""

    def __init__(self) -> None:
        super().__init__()
        size = 128
        self.bytes = nn.Embedding(PAD + 1, size, padding_idx=PAD)
        self.characters = nn.GRU(size, size // 2, batch_first=True, bidirectional=True)
        self.audible_time = nn.Sequential(nn.Linear(size, size // 2), nn.SiLU(), nn.Linear(size // 2, 1))
        self.position = nn.Parameter(torch.randn(1, MOMENTS, size) * 0.05)
        self.attend = nn.MultiheadAttention(size, num_heads=4, batch_first=True)
        self.muscles = nn.Sequential(
            nn.Conv1d(size * 2, size * 2, 5, padding=2), nn.SiLU(),
            nn.Conv1d(size * 2, size * 2, 5, padding=2), nn.SiLU(),
            nn.Conv1d(size * 2, size * 2, 5, padding=2), nn.SiLU(),
            nn.Conv1d(size * 2, BANDS, 3, padding=1),
        )
        self.register_buffer("rehearsal_clock", torch.linspace(0, 1, MOMENTS), persistent=False)

    def forward(self, letters: Tensor) -> tuple[Tensor, Tensor]:
        active = letters != PAD
        length = active.sum(-1, keepdim=True)
        features, _ = self.characters(self.bytes(letters))
        context = (features * active[..., None]).sum(dim=1) / length
        position = self.position.expand(len(letters), -1, -1)
        relative = torch.arange(MAX_LENGTH + 2, device=letters.device)[None] / (length - 1).clamp_min(1)
        locality = -18 * (relative[:, None, :] - self.rehearsal_clock[None, :, None]).square()
        locality = locality.masked_fill(~active[:, None], -torch.inf)
        focus, _ = self.attend(position, features, features,
                               attn_mask=locality.repeat_interleave(self.attend.num_heads, dim=0), need_weights=False)
        drive = self.muscles(torch.cat((focus, position), dim=-1).transpose(1, 2)).transpose(1, 2)
        duration = self.audible_time(context).squeeze(-1)
        return drive, duration

    @torch.inference_mode()
    def express(self, words: list[bytes]) -> list[np.ndarray]:
        drives, length = self(encode(words, self.position.device))
        durations = (length.exp() * 200).round().int().tolist()
        return [sound(sample, duration) for sample, duration in zip(drives, durations, strict=True)]


def load_voice(path: Path, device: torch.device) -> Voice:
    trained = torch.load(path, map_location="cpu", weights_only=True)
    if trained.get("format") != "hearth-acoustic-v1":
        raise ValueError("Expected an audio motor checkpoint")
    model = Voice().to(device)
    model.load_state_dict(trained["weights"])
    return model.eval()

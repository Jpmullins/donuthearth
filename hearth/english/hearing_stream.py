"""Sound advances with the world clock and produces fixed-duration ear samples."""

from __future__ import annotations

from collections import deque
from io import BytesIO
import wave

import numpy as np

from .voice import RATE


TICK_SECONDS = 0.125
TICK_SAMPLES = int(RATE * TICK_SECONDS)
HOP = 200
WINDOW = 400
SLICES = TICK_SAMPLES // HOP
BANDS = 48
HISTORY_TICKS = 60

_HANN = np.hanning(WINDOW).astype(np.float32)
_BAND_EDGES = np.maximum.accumulate(
    np.maximum(np.arange(BANDS + 1), np.rint(np.geomspace(1, WINDOW // 2, BANDS + 1)).astype(int)))
_BAND_EDGES[0] = 0


def read_wave(wav: bytes) -> np.ndarray:
    """Return sound at the simulated microphone's sample rate."""
    with wave.open(BytesIO(wav), "rb") as src:
        if src.getnchannels() != 1 or src.getsampwidth() != 2:
            raise ValueError("The sound stream accepts mono, 16-bit PCM audio")
        rate = src.getframerate()
        source = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not len(source) or rate == RATE:
        return source
    times = np.arange(round(len(source) * RATE / rate)) * rate / RATE
    return np.interp(times, np.arange(len(source)), source).astype(np.float32)


def spectrum(samples: np.ndarray) -> np.ndarray:
    """Encode evenly spaced microphone windows, including ambience and silence."""
    windows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
    magnitude = np.abs(np.fft.rfft(windows * _HANN, axis=-1)[..., :WINDOW // 2]).astype(np.float32)
    bands = np.add.reduceat(magnitude, _BAND_EDGES[:-1], axis=-1) / np.diff(_BAND_EDGES)
    return np.log1p(0.20 * bands).astype(np.float32)


class Mouth:
    def __init__(self) -> None:
        self.pending: deque[np.ndarray] = deque()
        self.offset = 0

    @property
    def speaking(self) -> bool:
        return bool(self.pending)

    def enqueue(self, samples: np.ndarray) -> None:
        if len(samples):
            self.pending.append(samples)

    def advance(self) -> np.ndarray:
        chunk = np.zeros(TICK_SAMPLES, dtype=np.float32)
        written = 0
        while written < len(chunk) and self.pending:
            current = self.pending[0]
            width = min(len(current) - self.offset, len(chunk) - written)
            chunk[written:written + width] = current[self.offset:self.offset + width]
            self.offset += width
            written += width
            if self.offset == len(current):
                self.pending.popleft()
                self.offset = 0
        return chunk


class Microphone:
    def __init__(self) -> None:
        self.tail = np.zeros(WINDOW - HOP, dtype=np.float32)
        self.history = np.zeros((HISTORY_TICKS * SLICES, BANDS), dtype=np.float32)

    def advance(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.shape != (TICK_SAMPLES,):
            raise ValueError("Sound must advance exactly one world tick")
        samples = np.concatenate((self.tail, chunk))
        self.tail = samples[-(WINDOW - HOP):]
        self.history[:-SLICES] = self.history[SLICES:]
        self.history[-SLICES:] = spectrum(samples)
        return self.history

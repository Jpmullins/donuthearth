"""Let Mara and Ember hear one another through the workshop's timed sound."""

from collections.abc import Callable

import numpy as np

from .hearing_stream import Microphone, Mouth, TICK_SAMPLES, read_wave
from .mara import MaraBench
from .voice import pcm


class StreamMaraBench(MaraBench):
    def __init__(self, count: int, seed: int, *, recognize: Callable[[bytes], bytes] | None = None,
                 **options) -> None:
        self.mara_voice = [Mouth() for _ in range(count)]
        self.ember_voice = [Mouth() for _ in range(count)]
        self.microphones = [Microphone() for _ in range(count)]
        self.listening: list[list[np.ndarray]] = [[] for _ in range(count)]
        self.spoken_job = np.full(count, -1, dtype=np.int64)
        self.recognize = recognize
        self.last_audio_tick = 0
        self.sound_slice = np.zeros((count, TICK_SAMPLES), dtype=np.float32)
        super().__init__(count, seed, **options)

    def speak(self, row: int, waveform: np.ndarray) -> None:
        if self.ember_voice[row].speaking:
            raise ValueError("Ember's sound is already being produced")
        self.spoken_job[row] = self.job[row]
        self.ember_voice[row].enqueue(waveform)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        self.deadline[mask] = 120

    def _caregiver_turns(self) -> np.ndarray:
        available = np.array([not source.speaking for source in self.mara_voice])
        speaking = np.array([source.speaking for source in self.ember_voice])
        listening = speaking & self.can_hear_ember()
        return super()._caregiver_turns() & available & ~listening

    def _capture_ember(self) -> np.ndarray:
        heard = [b""] * self.count
        audible = self.can_hear_ember()
        emitted = np.zeros_like(self.sound_slice)
        for i, source in enumerate(self.ember_voice):
            if not source.speaking:
                continue
            emitted[i] = source.advance()
            self.listening[i].append(emitted[i] if audible[i] else np.zeros_like(emitted[i]))
            if not source.speaking:
                samples = np.concatenate(self.listening[i])
                self.listening[i].clear()
                if self.recognize and self.spoken_job[i] == self.job[i] and not self.muted and np.any(samples):
                    heard[i] = self.recognize(pcm(samples))
        if any(heard):
            self.receive_from_ember(heard)
        return emitted

    def _partner_speech(self) -> None:
        advanced = self.clock > self.last_audio_tick
        if advanced:
            own = self._capture_ember()
        super()._partner_speech()
        for i, waveform in self.recorded.items():
            self.mara_voice[i].enqueue(read_wave(waveform))
        if advanced:
            for i, microphone in enumerate(self.microphones):
                proximity = 1 / (1 + 0.16 * abs(self.partner_x[i] - self.body_position[i]))
                self.sound_slice[i] = self.mara_voice[i].advance() * proximity + 0.22 * own[i]
                noise = self._ambient_sound(i)
                if noise is not None:
                    self.sound_slice[i, :len(noise)] += noise
                microphone.advance(self.sound_slice[i])
            self.last_audio_tick = self.clock

    def _ambient_sound(self, row: int) -> np.ndarray | None:
        return None

    def observe(self) -> np.ndarray:
        return self.physical_view()
